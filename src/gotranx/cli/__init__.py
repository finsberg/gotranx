import typing
from pathlib import Path
import warnings


import typer

from ..schemes import Scheme, get_scheme
from ..codegen import PythonFormat, CFormat, FloatType
from ..codegen.base import Shape
from ..exceptions import InvalidNamespace
from . import (
    gotran2c,
    gotran2cpp,
    gotran2cuda,
    gotran2py,
    gotran2julia,
    gotran2cytozoo,
    gotran2md,
    gotran2mtk,
    gotran2ufl,
)
from . import utils

app = typer.Typer()


def version_callback(show_version: bool):
    """Prints version information."""
    if show_version:
        from .. import __version__, __program_name__

        typer.echo(f"{__program_name__} {__version__}")
        raise typer.Exit()


def license_callback(show_license: bool):
    """Prints license information."""
    if show_license:
        from .. import __license__

        typer.echo(f"{__license__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        None,
        "--version",
        callback=version_callback,
        is_eager=True,
        help="Show version",
    ),
    license: bool = typer.Option(
        None,
        "--license",
        callback=license_callback,
        is_eager=True,
        help="Show license",
    ),
): ...


@app.command()
def convert(
    fname: typing.Optional[Path] = typer.Argument(
        None,
        exists=True,
        file_okay=True,
        dir_okay=False,
        writable=False,
        readable=True,
        resolve_path=True,
    ),
    to: str = typer.Option(
        "",
        "--to",
        help="Generate code to another programming language",
    ),
    outname: typing.Optional[str] = typer.Option(
        None,
        "-o",
        "--outname",
        help="Output name",
    ),
    remove_unused: bool = typer.Option(
        False,
        "--remove-unused",
        help="Remove unused variables",
    ),
    remove_singularities: bool = typer.Option(
        True,
        "--remove-singularities/--no-remove-singularities",
        help=(
            "Replace a small neighborhood of every removable singularity "
            "(e.g. x/(exp(x) - 1) at x = 0) with a truncated Taylor series"
        ),
    ),
    jax: bool = typer.Option(
        False,
        "--jax",
        help="Use JAX",
    ),
    version: bool = typer.Option(
        None,
        "--version",
        callback=version_callback,
        is_eager=True,
        help="Show version",
    ),
    license: bool = typer.Option(
        None,
        "--license",
        callback=license_callback,
        is_eager=True,
        help="Show license",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Verbose output",
    ),
    scheme: typing.Annotated[
        typing.Optional[typing.List[Scheme]],
        typer.Option(help="Numerical scheme for solving the ODE"),
    ] = None,
    stiff_states: typing.Annotated[
        typing.Optional[typing.List[str]],
        typer.Option(
            "-s",
            "--stiff-states",
            help="Stiff states for the hybrid_rush_larsen and hybrid_rush_larsen_2 schemes",
        ),
    ] = None,
    delta: float = typer.Option(
        1e-8,
        help="Delta value for the rush larsen schemes",
    ),
    cse: bool = typer.Option(
        True,
        "--cse/--no-cse",
        help=(
            "Factor out subexpressions shared by the linearized expressions "
            "in the rush larsen schemes. --no-cse inlines them instead, "
            "emitting no temporaries"
        ),
    ),
):
    warnings.warn(
        "convert command is deprecated, use ode2c, ode2py, ode2julia or cellml2ode instead",
        DeprecationWarning,
        stacklevel=1,
    )

    if fname is None:
        return typer.echo("No file specified")

    if to == "":
        # Check if outname is specified
        if outname is None:
            return typer.echo("No output name specified")
        else:
            to = Path(outname).suffix

    if to in {".c", ".h", "c"}:
        gotran2c.main(
            fname=fname,
            suffix=to,
            outname=outname,
            scheme=scheme,
            remove_unused=remove_unused,
            remove_singularities=remove_singularities,
            verbose=verbose,
            stiff_states=stiff_states,
            delta=delta,
            cse=cse,
        )
    if to in {".py", "python", "py"}:
        gotran2py.main(
            fname=fname,
            suffix=to,
            outname=outname,
            scheme=scheme,
            remove_unused=remove_unused,
            remove_singularities=remove_singularities,
            verbose=verbose,
            stiff_states=stiff_states,
            delta=delta,
            cse=cse,
        )

    if to in {".ode"}:
        from .cellml2ode import main as _main

        _main(fname=fname, outname=outname, verbose=verbose)


@app.command()
def compose(
    recipe: Path = typer.Argument(
        ...,
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        resolve_path=True,
        help="Recipe (TOML) file naming the parts and the glue file",
    ),
    outname: typing.Optional[Path] = typer.Option(
        None,
        "-o",
        "--outname",
        help="Output name, by default <recipe stem>.ode in the current directory",
    ),
    version: bool = typer.Option(
        None,
        "--version",
        callback=version_callback,
        is_eager=True,
        help="Show version",
    ),
    license: bool = typer.Option(
        None,
        "--license",
        callback=license_callback,
        is_eager=True,
        help="Show license",
    ),
) -> None:
    """Compose parts and a glue file into one .ode model, and print what each
    part or split needs from the others"""
    from .compose import main as _main
    from ..exceptions import CompositionError

    try:
        _main(recipe=recipe, outname=outname)
    except CompositionError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1)


@app.command()
def cellml2ode(
    fname: typing.Optional[Path] = typer.Argument(
        None,
        exists=True,
        file_okay=True,
        dir_okay=False,
        writable=False,
        readable=True,
        resolve_path=True,
    ),
    outname: typing.Optional[str] = typer.Option(
        None,
        "-o",
        "--outname",
        help="Output name",
    ),
    version: bool = typer.Option(
        None,
        "--version",
        callback=version_callback,
        is_eager=True,
        help="Show version",
    ),
    license: bool = typer.Option(
        None,
        "--license",
        callback=license_callback,
        is_eager=True,
        help="Show license",
    ),
    config: typing.Optional[Path] = typer.Option(
        None,
        "--config",
        help="Read configuration options from a configuration file",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Verbose output",
    ),
):
    if fname is None:
        return typer.echo("No file specified")

    config_data = utils.read_config(config)
    verbose = config_data.get("verbose", verbose)

    from .cellml2ode import main as _main

    _main(fname=fname, outname=outname, verbose=verbose)


@app.command()
def ode2cellml(
    fname: typing.Optional[Path] = typer.Argument(
        None,
        exists=True,
        file_okay=True,
        dir_okay=False,
        writable=False,
        readable=True,
        resolve_path=True,
    ),
    outname: typing.Optional[str] = typer.Option(
        None,
        "-o",
        "--outname",
        help="Output name",
    ),
    version: bool = typer.Option(
        None,
        "--version",
        callback=version_callback,
        is_eager=True,
        help="Show version",
    ),
    license: bool = typer.Option(
        None,
        "--license",
        callback=license_callback,
        is_eager=True,
        help="Show license",
    ),
    config: typing.Optional[Path] = typer.Option(
        None,
        "--config",
        help="Read configuration options from a configuration file",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Verbose output",
    ),
):
    if fname is None:
        return typer.echo("No file specified")

    config_data = utils.read_config(config)
    verbose = config_data.get("verbose", verbose)

    from .ode2cellml import main as _main

    _main(fname=fname, outname=outname, verbose=verbose)


@app.command()
def ode2py(
    fname: typing.Optional[Path] = typer.Argument(
        None,
        exists=True,
        file_okay=True,
        dir_okay=False,
        writable=False,
        readable=True,
        resolve_path=True,
    ),
    outname: typing.Optional[str] = typer.Option(
        None,
        "-o",
        "--outname",
        help="Output name",
    ),
    remove_unused: bool = typer.Option(
        False,
        "--remove-unused",
        help="Remove unused variables",
    ),
    remove_singularities: bool = typer.Option(
        True,
        "--remove-singularities/--no-remove-singularities",
        help=(
            "Replace a small neighborhood of every removable singularity "
            "(e.g. x/(exp(x) - 1) at x = 0) with a truncated Taylor series"
        ),
    ),
    version: bool = typer.Option(
        None,
        "--version",
        callback=version_callback,
        is_eager=True,
        help="Show version",
    ),
    license: bool = typer.Option(
        None,
        "--license",
        callback=license_callback,
        is_eager=True,
        help="Show license",
    ),
    config: typing.Optional[Path] = typer.Option(
        None,
        "-c",
        "--config",
        help="Read configuration options from a configuration file",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Verbose output",
    ),
    scheme: typing.Annotated[
        typing.List[Scheme],
        typer.Option(help="Numerical scheme for solving the ODE"),
    ] = [],
    stiff_states: typing.Annotated[
        typing.List[str],
        typer.Option(
            "-s",
            "--stiff-states",
            help="Stiff states for the hybrid_rush_larsen and hybrid_rush_larsen_2 schemes",
        ),
    ] = [],
    conservation_groups: typing.Annotated[
        typing.Optional[str],
        typer.Option(
            "--conservation-groups",
            help=(
                "States whose sum the conservative_rush_larsen schemes conserve, e.g. "
                "'C1,C2,O;A,B'. By default the groups are detected"
            ),
        ),
    ] = None,
    delta: float = typer.Option(
        1e-8,
        help="Delta value for the rush larsen schemes",
    ),
    cse: bool = typer.Option(
        True,
        "--cse/--no-cse",
        help=(
            "Factor out subexpressions shared by the linearized expressions "
            "in the rush larsen schemes. --no-cse inlines them instead, "
            "emitting no temporaries"
        ),
    ),
    format: PythonFormat = typer.Option(
        PythonFormat.black,
        "--format",
        "-f",
        help="Formatter for the output code",
    ),
    backend: gotran2py.Backend = typer.Option(
        gotran2py.Backend.numpy,
        "--backend",
        "-b",
        help="Backend for the generated code",
    ),
    shape: Shape = typer.Option(
        Shape.dynamic,
        "--shape",
        "-S",
        help="Shape of the output arrays",
    ),
):
    if fname is None:
        return typer.echo("No file specified")

    config_data = utils.read_config(config)
    verbose = config_data.get("verbose", verbose)
    delta = config_data.get("delta", delta)
    stiff_states = config_data.get("stiff_states", stiff_states)
    groups = config_data.get(
        "conservation_groups", utils.parse_conservation_groups(conservation_groups)
    )
    cse = utils.validate_cse(config_data.get("cse", cse))
    remove_singularities = utils.validate_remove_singularities(
        config_data.get("remove_singularities", remove_singularities)
    )
    scheme = config_data.get("scheme", scheme)
    shape = Shape(config_data.get("shape", shape))
    scheme = utils.validate_scheme(scheme)
    py_config = config_data.get("python", {})
    format = PythonFormat(py_config.get("format", format))
    backend = gotran2py.Backend(py_config.get("backend", backend))

    gotran2py.main(
        fname=fname,
        outname=outname,
        scheme=scheme,
        remove_unused=remove_unused,
        remove_singularities=remove_singularities,
        verbose=verbose,
        stiff_states=stiff_states,
        conservation_groups=groups,
        delta=delta,
        cse=cse,
        format=format,
        backend=backend,
        shape=shape,
    )


@app.command()
def ode2c(
    fname: typing.Optional[Path] = typer.Argument(
        None,
        exists=True,
        file_okay=True,
        dir_okay=False,
        writable=False,
        readable=True,
        resolve_path=True,
    ),
    to: str = typer.Option(
        ".h",
        "--to",
        help="Generate code to another programming language",
    ),
    outname: typing.Optional[str] = typer.Option(
        None,
        "-o",
        "--outname",
        help="Output name",
    ),
    remove_unused: bool = typer.Option(
        False,
        "--remove-unused",
        help="Remove unused variables",
    ),
    remove_singularities: bool = typer.Option(
        True,
        "--remove-singularities/--no-remove-singularities",
        help=(
            "Replace a small neighborhood of every removable singularity "
            "(e.g. x/(exp(x) - 1) at x = 0) with a truncated Taylor series"
        ),
    ),
    version: bool = typer.Option(
        None,
        "--version",
        callback=version_callback,
        is_eager=True,
        help="Show version",
    ),
    license: bool = typer.Option(
        None,
        "--license",
        callback=license_callback,
        is_eager=True,
        help="Show license",
    ),
    config: typing.Optional[Path] = typer.Option(
        None,
        "-c",
        "--config",
        help="Read configuration options from a configuration file",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Verbose output",
    ),
    scheme: typing.Annotated[
        typing.List[Scheme],
        typer.Option(help="Numerical scheme for solving the ODE"),
    ] = [],
    stiff_states: typing.Annotated[
        typing.List[str],
        typer.Option(
            "-s",
            "--stiff-states",
            help="Stiff states for the hybrid_rush_larsen and hybrid_rush_larsen_2 schemes",
        ),
    ] = [],
    conservation_groups: typing.Annotated[
        typing.Optional[str],
        typer.Option(
            "--conservation-groups",
            help=(
                "States whose sum the conservative_rush_larsen schemes conserve, e.g. "
                "'C1,C2,O;A,B'. By default the groups are detected"
            ),
        ),
    ] = None,
    delta: float = typer.Option(
        1e-8,
        help="Delta value for the rush larsen schemes",
    ),
    cse: bool = typer.Option(
        True,
        "--cse/--no-cse",
        help=(
            "Factor out subexpressions shared by the linearized expressions "
            "in the rush larsen schemes. --no-cse inlines them instead, "
            "emitting no temporaries"
        ),
    ),
    format: CFormat = typer.Option(
        CFormat.clang_format,
        "--format",
        "-f",
        help="Formatter for the output code",
    ),
):
    if fname is None:
        return typer.echo("No file specified")

    config_data = utils.read_config(config)
    verbose = config_data.get("verbose", verbose)
    delta = config_data.get("delta", delta)
    stiff_states = config_data.get("stiff_states", stiff_states)
    groups = config_data.get(
        "conservation_groups", utils.parse_conservation_groups(conservation_groups)
    )
    cse = utils.validate_cse(config_data.get("cse", cse))
    remove_singularities = utils.validate_remove_singularities(
        config_data.get("remove_singularities", remove_singularities)
    )
    scheme = config_data.get("scheme", scheme)
    scheme = utils.validate_scheme(scheme)
    c_config = config_data.get("c", {})
    to = c_config.get("to", to)
    format = CFormat(c_config.get("format", format))

    gotran2c.main(
        fname=fname,
        suffix=to,
        outname=outname,
        scheme=scheme,
        remove_unused=remove_unused,
        remove_singularities=remove_singularities,
        format=format,
        verbose=verbose,
        stiff_states=stiff_states,
        conservation_groups=groups,
        delta=delta,
        cse=cse,
    )


@app.command()
def ode2cpp(
    fname: typing.Optional[Path] = typer.Argument(
        None,
        exists=True,
        file_okay=True,
        dir_okay=False,
        writable=False,
        readable=True,
        resolve_path=True,
    ),
    to: str = typer.Option(
        ".hpp",
        "--to",
        help="Generate code to another programming language",
    ),
    outname: typing.Optional[str] = typer.Option(
        None,
        "-o",
        "--outname",
        help="Output name",
    ),
    remove_unused: bool = typer.Option(
        False,
        "--remove-unused",
        help="Remove unused variables",
    ),
    remove_singularities: bool = typer.Option(
        True,
        "--remove-singularities/--no-remove-singularities",
        help=(
            "Replace a small neighborhood of every removable singularity "
            "(e.g. x/(exp(x) - 1) at x = 0) with a truncated Taylor series"
        ),
    ),
    version: bool = typer.Option(
        None,
        "--version",
        callback=version_callback,
        is_eager=True,
        help="Show version",
    ),
    license: bool = typer.Option(
        None,
        "--license",
        callback=license_callback,
        is_eager=True,
        help="Show license",
    ),
    config: typing.Optional[Path] = typer.Option(
        None,
        "-c",
        "--config",
        help="Read configuration options from a configuration file",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Verbose output",
    ),
    scheme: typing.Annotated[
        typing.List[Scheme],
        typer.Option(help="Numerical scheme for solving the ODE"),
    ] = [],
    stiff_states: typing.Annotated[
        typing.List[str],
        typer.Option(
            "-s",
            "--stiff-states",
            help="Stiff states for the hybrid_rush_larsen and hybrid_rush_larsen_2 schemes",
        ),
    ] = [],
    delta: float = typer.Option(
        1e-8,
        help="Delta value for the rush larsen schemes",
    ),
    cse: bool = typer.Option(
        True,
        "--cse/--no-cse",
        help=(
            "Factor out subexpressions shared by the linearized expressions "
            "in the rush larsen schemes. --no-cse inlines them instead, "
            "emitting no temporaries"
        ),
    ),
    format: CFormat = typer.Option(
        CFormat.clang_format,
        "--format",
        "-f",
        help="Formatter for the output code",
    ),
    namespace: typing.Optional[str] = typer.Option(
        None,
        "--namespace",
        help="Namespace of the generated code (default: the name of the ODE)",
    ),
    float_type: FloatType = typer.Option(
        FloatType.double,
        "--float-type",
        help="Floating point type of the generated code",
    ),
):
    if fname is None:
        return typer.echo("No file specified")

    config_data = utils.read_config(config)
    verbose = config_data.get("verbose", verbose)
    delta = config_data.get("delta", delta)
    stiff_states = config_data.get("stiff_states", stiff_states)
    cse = utils.validate_cse(config_data.get("cse", cse))
    remove_singularities = utils.validate_remove_singularities(
        config_data.get("remove_singularities", remove_singularities)
    )
    scheme = config_data.get("scheme", scheme)
    scheme = utils.validate_scheme(scheme)
    cpp_config = config_data.get("cpp", {})
    to = cpp_config.get("to", to)
    format = CFormat(cpp_config.get("format", format))
    # A namespace is per model, so an explicit --namespace wins over the config file
    if namespace is None:
        namespace = cpp_config.get("namespace")
    float_type = FloatType(cpp_config.get("float_type", float_type))

    try:
        gotran2cpp.main(
            fname=fname,
            suffix=to,
            outname=outname,
            scheme=scheme,
            remove_unused=remove_unused,
            remove_singularities=remove_singularities,
            format=format,
            verbose=verbose,
            stiff_states=stiff_states,
            delta=delta,
            cse=cse,
            namespace=namespace,
            float_type=float_type,
        )
    except InvalidNamespace as e:
        # The default namespace is the ODE's name, so it is only checked once the ODE is loaded
        raise typer.BadParameter(str(e), param_hint="--namespace") from e


@app.command()
def ode2cuda(
    fname: typing.Optional[Path] = typer.Argument(
        None,
        exists=True,
        file_okay=True,
        dir_okay=False,
        writable=False,
        readable=True,
        resolve_path=True,
    ),
    to: str = typer.Option(
        ".cuh",
        "--to",
        help="Generate code to another programming language",
    ),
    outname: typing.Optional[str] = typer.Option(
        None,
        "-o",
        "--outname",
        help="Output name",
    ),
    remove_unused: bool = typer.Option(
        False,
        "--remove-unused",
        help="Remove unused variables",
    ),
    remove_singularities: bool = typer.Option(
        True,
        "--remove-singularities/--no-remove-singularities",
        help=(
            "Replace a small neighborhood of every removable singularity "
            "(e.g. x/(exp(x) - 1) at x = 0) with a truncated Taylor series"
        ),
    ),
    version: bool = typer.Option(
        None,
        "--version",
        callback=version_callback,
        is_eager=True,
        help="Show version",
    ),
    license: bool = typer.Option(
        None,
        "--license",
        callback=license_callback,
        is_eager=True,
        help="Show license",
    ),
    config: typing.Optional[Path] = typer.Option(
        None,
        "-c",
        "--config",
        help="Read configuration options from a configuration file",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Verbose output",
    ),
    scheme: typing.Annotated[
        typing.List[Scheme],
        typer.Option(help="Numerical scheme for solving the ODE"),
    ] = [],
    stiff_states: typing.Annotated[
        typing.List[str],
        typer.Option(
            "-s",
            "--stiff-states",
            help="Stiff states for the hybrid_rush_larsen and hybrid_rush_larsen_2 schemes",
        ),
    ] = [],
    delta: float = typer.Option(
        1e-8,
        help="Delta value for the rush larsen schemes",
    ),
    cse: bool = typer.Option(
        True,
        "--cse/--no-cse",
        help=(
            "Factor out subexpressions shared by the linearized expressions "
            "in the rush larsen schemes. --no-cse inlines them instead, "
            "emitting no temporaries"
        ),
    ),
    format: CFormat = typer.Option(
        CFormat.clang_format,
        "--format",
        "-f",
        help="Formatter for the output code",
    ),
    namespace: typing.Optional[str] = typer.Option(
        None,
        "--namespace",
        help="Namespace of the generated code (default: the name of the ODE)",
    ),
    float_type: FloatType = typer.Option(
        FloatType.double,
        "--float-type",
        help="Floating point type of the generated code",
    ),
):
    if fname is None:
        return typer.echo("No file specified")

    config_data = utils.read_config(config)
    verbose = config_data.get("verbose", verbose)
    delta = config_data.get("delta", delta)
    stiff_states = config_data.get("stiff_states", stiff_states)
    cse = utils.validate_cse(config_data.get("cse", cse))
    remove_singularities = utils.validate_remove_singularities(
        config_data.get("remove_singularities", remove_singularities)
    )
    scheme = config_data.get("scheme", scheme)
    scheme = utils.validate_scheme(scheme)
    cuda_config = config_data.get("cuda", {})
    to = cuda_config.get("to", to)
    format = CFormat(cuda_config.get("format", format))
    # A namespace is per model, so an explicit --namespace wins over the config file
    if namespace is None:
        namespace = cuda_config.get("namespace")
    float_type = FloatType(cuda_config.get("float_type", float_type))

    try:
        gotran2cuda.main(
            fname=fname,
            suffix=to,
            outname=outname,
            scheme=scheme,
            remove_unused=remove_unused,
            remove_singularities=remove_singularities,
            format=format,
            verbose=verbose,
            stiff_states=stiff_states,
            delta=delta,
            cse=cse,
            namespace=namespace,
            float_type=float_type,
        )
    except InvalidNamespace as e:
        # The default namespace is the ODE's name, so it is only checked once the ODE is loaded
        raise typer.BadParameter(str(e), param_hint="--namespace") from e


@app.command()
def ode2julia(
    fname: typing.Optional[Path] = typer.Argument(
        None,
        exists=True,
        file_okay=True,
        dir_okay=False,
        writable=False,
        readable=True,
        resolve_path=True,
    ),
    outname: typing.Optional[str] = typer.Option(
        None,
        "-o",
        "--outname",
        help="Output name",
    ),
    remove_unused: bool = typer.Option(
        False,
        "--remove-unused",
        help="Remove unused variables",
    ),
    remove_singularities: bool = typer.Option(
        True,
        "--remove-singularities/--no-remove-singularities",
        help=(
            "Replace a small neighborhood of every removable singularity "
            "(e.g. x/(exp(x) - 1) at x = 0) with a truncated Taylor series"
        ),
    ),
    version: bool = typer.Option(
        None,
        "--version",
        callback=version_callback,
        is_eager=True,
        help="Show version",
    ),
    license: bool = typer.Option(
        None,
        "--license",
        callback=license_callback,
        is_eager=True,
        help="Show license",
    ),
    config: typing.Optional[Path] = typer.Option(
        None,
        "-c",
        "--config",
        help="Read configuration options from a configuration file",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Verbose output",
    ),
    scheme: typing.Annotated[
        typing.List[Scheme],
        typer.Option(help="Numerical scheme for solving the ODE"),
    ] = [],
    stiff_states: typing.Annotated[
        typing.List[str],
        typer.Option(
            "-s",
            "--stiff-states",
            help="Stiff states for the hybrid_rush_larsen and hybrid_rush_larsen_2 schemes",
        ),
    ] = [],
    delta: float = typer.Option(
        1e-8,
        help="Delta value for the rush larsen schemes",
    ),
    cse: bool = typer.Option(
        True,
        "--cse/--no-cse",
        help=(
            "Factor out subexpressions shared by the linearized expressions "
            "in the rush larsen schemes. --no-cse inlines them instead, "
            "emitting no temporaries"
        ),
    ),
    type_stable: bool = typer.Option(
        False,
        "--type-stable",
        help="Add TYPE to the function signature",
    ),
    # format: CFormat = typer.Option(
    #     CFormat.clang_format,
    #     "--format",
    #     "-f",
    #     help="Formatter for the output code",
    # ),
):
    if fname is None:
        return typer.echo("No file specified")

    config_data = utils.read_config(config)
    verbose = config_data.get("verbose", verbose)
    delta = config_data.get("delta", delta)
    stiff_states = config_data.get("stiff_states", stiff_states)
    cse = utils.validate_cse(config_data.get("cse", cse))
    remove_singularities = utils.validate_remove_singularities(
        config_data.get("remove_singularities", remove_singularities)
    )
    scheme = config_data.get("scheme", scheme)
    scheme = utils.validate_scheme(scheme)
    # c_config = config_data.get("c", {})
    # format = CFormat(c_config.get("format", format))

    gotran2julia.main(
        fname=fname,
        outname=outname,
        scheme=scheme,
        remove_unused=remove_unused,
        remove_singularities=remove_singularities,
        verbose=verbose,
        stiff_states=stiff_states,
        delta=delta,
        cse=cse,
        type_stable=type_stable,
    )


@app.command()
def ode2cytozoo(
    fname: typing.Optional[Path] = typer.Argument(
        None, exists=True, file_okay=True, dir_okay=False, readable=True, resolve_path=True
    ),
    outname: typing.Optional[str] = typer.Option(None, "-o", "--outname", help="Output name"),
    model_name: typing.Optional[str] = typer.Option(
        None, "--model-name", help="Julia struct name (default: the ODE name in PascalCase)"
    ),
    v_name: typing.Optional[str] = typer.Option(
        None,
        "--v-name",
        help="State holding the transmembrane potential (default: v). "
        "Cannot be combined with --no-potential",
    ),
    no_potential: bool = typer.Option(
        False,
        "--no-potential",
        help="Generate a model without a transmembrane potential: no "
        "transmembrane_potential_index method and no state is looked up",
    ),
    supertype: str = typer.Option(
        gotran2cytozoo.DEFAULT_SUPERTYPE,
        "--supertype",
        help="Julia supertype of the generated struct. A bare or dotted name; "
        "anything but the default must be imported where the file is included",
    ),
    remove_component: typing.Optional[typing.List[str]] = typer.Option(
        None,
        "--remove-component",
        help="Generate the model without this component (repeatable). What the rest "
        "reads from it becomes an input: a trailing writable parameter, NaN until set",
    ),
    keep_component: typing.Optional[str] = typer.Option(
        None,
        "--keep-component",
        help="Generate only this component. What it reads from the other components "
        "becomes an input: a trailing writable parameter, NaN until set",
    ),
    remove_unused: bool = typer.Option(False, "--remove-unused", help="Remove unused variables"),
    remove_singularities: bool = typer.Option(
        True,
        "--remove-singularities/--no-remove-singularities",
        help=(
            "Replace a small neighborhood of every removable singularity "
            "(e.g. x/(exp(x) - 1) at x = 0) with a truncated Taylor series"
        ),
    ),
    version: bool = typer.Option(
        None,
        "--version",
        callback=version_callback,
        is_eager=True,
        help="Show version",
    ),
    license: bool = typer.Option(
        None,
        "--license",
        callback=license_callback,
        is_eager=True,
        help="Show license",
    ),
    config: typing.Optional[Path] = typer.Option(
        None,
        "-c",
        "--config",
        help="Read configuration options from a configuration file",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
):
    if fname is None:
        return typer.echo("No file specified")

    config_data = utils.read_config(config)
    verbose = config_data.get("verbose", verbose)
    remove_singularities = utils.validate_remove_singularities(
        config_data.get("remove_singularities", remove_singularities)
    )
    cytozoo_config = config_data.get("cytozoo", {})
    model_name = cytozoo_config.get("model_name", model_name)
    v_name = cytozoo_config.get("v_name", v_name)
    supertype = cytozoo_config.get("supertype", supertype)
    no_potential = utils.validate_no_potential(cytozoo_config.get("no_potential", no_potential))
    if no_potential:
        if v_name is not None:
            raise typer.BadParameter(
                f"a potential name ({v_name!r}) cannot be combined with --no-potential "
                "(CLI option or `no_potential` in the config)",
                param_hint="--no-potential",
            )
        v_name_resolved = None
    else:
        v_name_resolved = "v" if v_name is None else v_name

    gotran2cytozoo.main(
        fname=fname,
        outname=outname,
        model_name=model_name,
        v_name=v_name_resolved,
        supertype=supertype,
        remove_unused=remove_unused,
        remove_singularities=remove_singularities,
        verbose=verbose,
        remove_component=remove_component,
        keep_component=keep_component,
    )


@app.command()
def ode2mtk(
    fname: typing.Optional[Path] = typer.Argument(
        None,
        exists=True,
        file_okay=True,
        dir_okay=False,
        writable=False,
        readable=True,
        resolve_path=True,
    ),
    outname: typing.Optional[str] = typer.Option(
        None,
        "-o",
        "--outname",
        help="Output name",
    ),
    remove_unused: bool = typer.Option(
        False,
        "--remove-unused",
        help="Remove unused variables",
    ),
    remove_singularities: bool = typer.Option(
        True,
        "--remove-singularities/--no-remove-singularities",
        help=(
            "Replace a small neighborhood of every removable singularity "
            "(e.g. x/(exp(x) - 1) at x = 0) with a truncated Taylor series"
        ),
    ),
    version: bool = typer.Option(
        None,
        "--version",
        callback=version_callback,
        is_eager=True,
        help="Show version",
    ),
    license: bool = typer.Option(
        None,
        "--license",
        callback=license_callback,
        is_eager=True,
        help="Show license",
    ),
    config: typing.Optional[Path] = typer.Option(
        None,
        "-c",
        "--config",
        help="Read configuration options from a configuration file",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Verbose output",
    ),
):
    if fname is None:
        return typer.echo("No file specified")

    config_data = utils.read_config(config)
    verbose = config_data.get("verbose", verbose)
    remove_unused = config_data.get("remove_unused", remove_unused)
    remove_singularities = utils.validate_remove_singularities(
        config_data.get("remove_singularities", remove_singularities)
    )
    gotran2mtk.main(
        fname=fname,
        outname=outname,
        remove_unused=remove_unused,
        remove_singularities=remove_singularities,
        verbose=verbose,
    )


@app.command()
def list_schemes():
    from rich.console import Console
    from rich.table import Table

    table = Table(title="Scheme")

    table.add_column("Name", style="cyan", no_wrap=True)
    table.add_column("Key", style="magenta")
    table.add_column("Extra args", style="green")

    def get_extra_arg_names(f):
        import inspect

        args = inspect.signature(f).parameters.keys()
        return [a for a in args if a not in ["ode", "dt", "name", "printer", "remove_unused"]]

    for scheme in Scheme:
        if scheme in [Scheme.forward_explicit_euler, Scheme.forward_generalized_rush_larsen]:
            # These are deprecated
            continue
        f = get_scheme(scheme.value)
        extra_args = str(get_extra_arg_names(f))
        table.add_row(
            " ".join(map(str.capitalize, scheme.name.split("_"))), scheme.value, extra_args
        )

    console = Console()
    console.print(table)


@app.command()
def inspect(
    fname: typing.Optional[Path] = typer.Argument(
        None,
        exists=True,
        file_okay=True,
        dir_okay=False,
        writable=False,
        readable=True,
        resolve_path=True,
    ),
):
    typer.echo("Hello from inspect")


@app.command()
def ode2md(
    fname: typing.Optional[Path] = typer.Argument(
        None,
        exists=True,
        file_okay=True,
        dir_okay=False,
        writable=False,
        readable=True,
        resolve_path=True,
    ),
    outname: typing.Optional[str] = typer.Option(
        None,
        "-o",
        "--outname",
        help="Output name",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Verbose output",
    ),
    pdf: bool = typer.Option(
        False,
        "--pdf",
        help="Generate PDF output",
    ),
    remove_singularities: bool = typer.Option(
        True,
        "--remove-singularities/--no-remove-singularities",
        help=(
            "Replace a small neighborhood of every removable singularity "
            "(e.g. x/(exp(x) - 1) at x = 0) with a truncated Taylor series"
        ),
    ),
):
    if fname is None:
        return typer.echo("No file specified")

    gotran2md.main(
        fname=fname,
        outname=outname,
        verbose=verbose,
        pdf=pdf,
        remove_singularities=remove_singularities,
    )


@app.command()
def ode2ufl(
    fname: typing.Optional[Path] = typer.Argument(
        None,
        exists=True,
        file_okay=True,
        dir_okay=False,
        writable=False,
        readable=True,
        resolve_path=True,
    ),
    outname: typing.Optional[str] = typer.Option(
        None,
        "-o",
        "--outname",
        help="Output name",
    ),
    remove_unused: bool = typer.Option(
        False,
        "--remove-unused",
        help="Remove unused variables",
    ),
    remove_singularities: bool = typer.Option(
        True,
        "--remove-singularities/--no-remove-singularities",
        help=(
            "Replace a small neighborhood of every removable singularity "
            "(e.g. x/(exp(x) - 1) at x = 0) with a truncated Taylor series"
        ),
    ),
    version: bool = typer.Option(
        None,
        "--version",
        callback=version_callback,
        is_eager=True,
        help="Show version",
    ),
    license: bool = typer.Option(
        None,
        "--license",
        callback=license_callback,
        is_eager=True,
        help="Show license",
    ),
    config: typing.Optional[Path] = typer.Option(
        None,
        "-c",
        "--config",
        help="Read configuration options from a configuration file",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Verbose output",
    ),
    scheme: typing.Annotated[
        typing.List[Scheme],
        typer.Option(help="Numerical scheme for solving the ODE"),
    ] = [],
    stiff_states: typing.Annotated[
        typing.List[str],
        typer.Option(
            "-s",
            "--stiff-states",
            help="Stiff states for the hybrid_rush_larsen and hybrid_rush_larsen_2 schemes",
        ),
    ] = [],
    conservation_groups: typing.Annotated[
        typing.Optional[str],
        typer.Option(
            "--conservation-groups",
            help=(
                "States whose sum the conservative_rush_larsen schemes conserve, e.g. "
                "'C1,C2,O;A,B'. By default the groups are detected"
            ),
        ),
    ] = None,
    delta: float = typer.Option(
        1e-8,
        help="Delta value for the rush larsen schemes",
    ),
    cse: bool = typer.Option(
        True,
        "--cse/--no-cse",
        help=(
            "Factor out subexpressions shared by the linearized expressions "
            "in the rush larsen schemes. --no-cse inlines them instead, "
            "emitting no temporaries"
        ),
    ),
    format: PythonFormat = typer.Option(
        PythonFormat.black,
        "--format",
        "-f",
        help="Formatter for the output code",
    ),
    shape: Shape = typer.Option(
        Shape.dynamic,
        "--shape",
        "-S",
        help="Shape of the output arrays",
    ),
):
    if fname is None:
        return typer.echo("No file specified")

    config_data = utils.read_config(config)
    verbose = config_data.get("verbose", verbose)
    delta = config_data.get("delta", delta)
    stiff_states = config_data.get("stiff_states", stiff_states)
    groups = config_data.get(
        "conservation_groups", utils.parse_conservation_groups(conservation_groups)
    )
    cse = utils.validate_cse(config_data.get("cse", cse))
    remove_singularities = utils.validate_remove_singularities(
        config_data.get("remove_singularities", remove_singularities)
    )
    scheme = config_data.get("scheme", scheme)
    shape = Shape(config_data.get("shape", shape))
    scheme = utils.validate_scheme(scheme)
    py_config = config_data.get("python", {})
    format = PythonFormat(py_config.get("format", format))

    gotran2ufl.main(
        fname=fname,
        outname=outname,
        scheme=scheme,
        remove_unused=remove_unused,
        remove_singularities=remove_singularities,
        verbose=verbose,
        stiff_states=stiff_states,
        conservation_groups=groups,
        delta=delta,
        cse=cse,
        format=format,
        shape=shape,
    )
