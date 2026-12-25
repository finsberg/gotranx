import re
from textwrap import dedent
from unittest import mock
import gotranx
import pytest
from pathlib import Path
from typer.testing import CliRunner

try:
    import myokit
except ImportError:
    myokit = None

here = Path(__file__).parent.absolute()
runner = CliRunner()


def strip_ansi(text: str) -> str:
    # Typer forces colour when GITHUB_ACTIONS is set, which splits words like --namespace
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


@pytest.fixture(scope="session")
def config_file(tmp_path_factory):
    text = dedent(
        """
        [tool.gotranx]
        scheme = ["hybrid_rush_larsen"]
        stiff_states = ["x", "y"]
        verbose = true
        delta = 1e-3

        [tool.gotranx.python]
        format = "ruff"

        [tool.gotranx.c]
        format = "none"
        to = ".c"
        """
    )
    fname = tmp_path_factory.mktemp("data") / "pyproject.toml"
    fname.write_text(text)
    yield fname
    fname.unlink()


@pytest.fixture(scope="module")
def all_schemes():
    args = []
    for scheme in gotranx.schemes.Scheme:
        args.append("--scheme")
        args.append(scheme.value)
    return args


@pytest.fixture(scope="module")
def odefile(tmp_path_factory):
    expr = """
    parameters(a=0)
    parameters("My component",
    sigma=ScalarParam(12.0, description="Some description"),
    rho=21.0,
    beta=2.4
    )
    states("My component", x=1.0, y=2.0,z=3.05)

    expressions("My component")
    dy_dt = x*(rho - z) - y # millivolt
    dx_dt = sigma*(-x + y)
    dz_dt = -beta*z + x*y
    """
    fname = tmp_path_factory.mktemp("data") / "lorentz.ode"
    fname.write_text(expr)
    yield fname
    fname.unlink()


def test_cli_version():
    result = runner.invoke(gotranx.cli.app, "--version")
    assert result.exit_code == 0
    assert "gotranx" in result.stdout


def test_cli_license():
    result = runner.invoke(gotranx.cli.app, "--license")
    assert result.exit_code == 0
    assert "MIT" in result.stdout


def test_gotran2py_old(odefile, all_schemes):
    outfile = odefile.with_suffix(".py")

    result = runner.invoke(
        gotranx.cli.app, ["convert", str(odefile), "--to", ".py", "-o", str(outfile)] + all_schemes
    )
    assert result.exit_code == 0
    assert "lorentz.py" in result.stdout
    assert "lorentz" in result.stdout
    assert outfile.is_file()

    code = outfile.read_text()
    for scheme in gotranx.schemes.Scheme:
        assert scheme.value in code
    assert "rhs" in code
    assert "init_state_values" in code
    assert "init_parameter_values" in code
    assert "monitor_index" in code
    assert "state_index" in code
    assert "parameter_index" in code

    outfile.unlink()


def test_gotran2c_old(odefile, all_schemes):
    outfile = odefile.with_suffix(".h")
    result = runner.invoke(
        gotranx.cli.app, ["convert", str(odefile), "--to", ".h", "-o", str(outfile)] + all_schemes
    )
    assert result.exit_code == 0

    assert "lorentz.h" in result.stdout
    assert "lorentz" in result.stdout
    assert outfile.is_file()

    code = outfile.read_text()
    for scheme in gotranx.schemes.Scheme:
        assert scheme.value in code
    assert "rhs" in code
    assert "init_state_values" in code
    assert "init_parameter_values" in code
    assert "monitor_index" in code
    assert "state_index" in code
    assert "parameter_index" in code

    outfile.with_suffix(".h").unlink()


@pytest.mark.skipif(myokit is None, reason="myokit not installed")
def test_cellml2ode_old():
    cellmlfile = here / "cellml_files" / "noble_1962.cellml"
    out_odefile = cellmlfile.with_suffix(".ode")
    result = runner.invoke(
        gotranx.cli.app,
        ["convert", str(cellmlfile), "-o", cellmlfile.with_suffix(".ode")],
    )
    assert result.exit_code == 0

    assert f"Wrote {out_odefile}" in result.stdout
    assert out_odefile.is_file()
    # Check that we can load the file
    ode = gotranx.load_ode(out_odefile)
    assert ode is not None
    out_odefile.unlink()


@pytest.mark.skipif(myokit is None, reason="myokit not installed")
def test_cellml2ode():
    cellmlfile = here / "cellml_files" / "noble_1962.cellml"
    out_odefile = cellmlfile.with_suffix(".ode")
    result = runner.invoke(
        gotranx.cli.app,
        ["cellml2ode", str(cellmlfile), "-o", cellmlfile.with_suffix(".ode")],
    )
    assert result.exit_code == 0

    assert f"Wrote {out_odefile}" in result.stdout
    assert out_odefile.is_file()
    # Check that we can load the file
    ode = gotranx.load_ode(out_odefile)
    assert ode is not None
    out_odefile.unlink()


@pytest.mark.skipif(myokit is None, reason="myokit not installed")
def test_ode2cellml(odefile):
    out_cellmlfile = odefile.with_suffix(".cellml")
    result = runner.invoke(
        gotranx.cli.app,
        ["ode2cellml", str(odefile), "-o", str(out_cellmlfile)],
    )
    assert result.exit_code == 0

    assert f"Wrote {out_cellmlfile}" in result.stdout
    assert out_cellmlfile.is_file()
    out_cellmlfile.unlink()


@pytest.mark.skipif(myokit is None, reason="myokit not installed")
def test_roundtrip_ode_to_cellml_to_ode(odefile):
    # odefile has a named component containing a space ("My component") and
    # a parameter named "beta", which collides with a sympy builtin - both
    # of these used to break the ode -> cellml conversion or the round trip.
    original_ode = gotranx.load_ode(odefile)

    cellmlfile = odefile.with_name("lorentz_roundtrip.cellml")
    result = runner.invoke(gotranx.cli.app, ["ode2cellml", str(odefile), "-o", str(cellmlfile)])
    assert result.exit_code == 0
    assert cellmlfile.is_file()

    roundtrip_odefile = odefile.with_name("lorentz_roundtrip.ode")
    result = runner.invoke(
        gotranx.cli.app, ["cellml2ode", str(cellmlfile), "-o", str(roundtrip_odefile)]
    )
    assert result.exit_code == 0
    assert roundtrip_odefile.is_file()

    roundtrip_ode = gotranx.load_ode(roundtrip_odefile)
    assert roundtrip_ode.num_states == original_ode.num_states
    assert roundtrip_ode.num_parameters == original_ode.num_parameters

    cellmlfile.unlink()
    roundtrip_odefile.unlink()


@pytest.mark.skipif(myokit is None, reason="myokit not installed")
def test_roundtrip_cellml_to_ode_to_cellml():
    cellmlfile = here / "cellml_files" / "noble_1962.cellml"

    odefile = cellmlfile.with_suffix(".ode")
    result = runner.invoke(gotranx.cli.app, ["cellml2ode", str(cellmlfile), "-o", str(odefile)])
    assert result.exit_code == 0
    assert odefile.is_file()
    original_ode = gotranx.load_ode(odefile)

    roundtrip_cellmlfile = odefile.with_suffix(".roundtrip.cellml")
    result = runner.invoke(
        gotranx.cli.app, ["ode2cellml", str(odefile), "-o", str(roundtrip_cellmlfile)]
    )
    assert result.exit_code == 0
    assert roundtrip_cellmlfile.is_file()

    roundtrip_odefile = roundtrip_cellmlfile.with_suffix(".ode")
    result = runner.invoke(
        gotranx.cli.app,
        ["cellml2ode", str(roundtrip_cellmlfile), "-o", str(roundtrip_odefile)],
    )
    assert result.exit_code == 0
    roundtrip_ode = gotranx.load_ode(roundtrip_odefile)

    assert roundtrip_ode.num_states == original_ode.num_states
    assert roundtrip_ode.num_parameters == original_ode.num_parameters

    odefile.unlink()
    roundtrip_cellmlfile.unlink()
    roundtrip_odefile.unlink()


@pytest.mark.parametrize("backend", gotranx.cli.gotran2py.Backend)
@pytest.mark.parametrize("format", gotranx.codegen.PythonFormat)
def test_gotran2py(backend, format, odefile, all_schemes):
    outfile = odefile.with_suffix(".py")

    stiff_states = ["-s", "x", "-s", "y", "-s", "w"]

    result = runner.invoke(
        gotranx.cli.app,
        ["ode2py", str(odefile), "-v", "-o", str(outfile), "-f", format.value, "-b", backend.value]
        + all_schemes
        + stiff_states,
    )
    assert result.exit_code == 0
    assert "lorentz.py" in result.stdout
    assert "lorentz" in result.stdout
    if format != gotranx.codegen.PythonFormat.none:
        assert "Applying formatter" in result.stdout
        assert format.value in result.stdout

    assert outfile.is_file()

    code = outfile.read_text()
    for scheme in gotranx.schemes.Scheme:
        assert scheme.value in code
    assert "rhs" in code
    assert "init_state_values" in code
    assert "init_parameter_values" in code
    assert "monitor_index" in code
    assert "state_index" in code
    assert "parameter_index" in code

    if backend == gotranx.cli.gotran2py.Backend.jax:
        assert "jax" in code

    outfile.unlink()


@pytest.mark.parametrize("format", gotranx.codegen.CFormat)
@pytest.mark.parametrize("suffix", [".h", ".c"])
def test_gotran2c(format, suffix, odefile, all_schemes):
    outfile = odefile.with_suffix(suffix)
    result = runner.invoke(
        gotranx.cli.app,
        ["ode2c", str(odefile), "-v", "--to", suffix, "-f", format.value, "-o", str(outfile)]
        + all_schemes,
    )
    assert result.exit_code == 0

    assert f"lorentz{suffix}" in result.stdout
    assert "lorentz" in result.stdout
    assert outfile.is_file()

    code = outfile.read_text()
    for scheme in gotranx.schemes.Scheme:
        assert scheme.value in code
    assert "rhs" in code
    assert "init_state_values" in code
    assert "init_parameter_values" in code
    assert "monitor_index" in code
    assert "state_index" in code
    assert "parameter_index" in code

    outfile.with_suffix(suffix).unlink()


def test_ode2py_config_file(odefile, config_file):
    outfile = odefile.with_suffix(".py")
    result = runner.invoke(
        gotranx.cli.app,
        ["ode2py", str(odefile), "-c", str(config_file), "-o", str(outfile)],
    )
    assert result.exit_code == 0
    assert "lorentz.py" in result.stdout
    assert "lorentz" in result.stdout
    assert "stiff_states=['x', 'y']" in result.stdout
    assert "Applying formatter" in result.stdout
    assert "ruff" in result.stdout
    assert outfile.is_file()
    code = outfile.read_text()
    assert "hybrid_rush_larsen" in code
    outfile.unlink()


def test_ode2c_config_file(odefile, config_file):
    outfile = odefile.with_suffix(".c")
    result = runner.invoke(
        gotranx.cli.app,
        ["ode2c", str(odefile), "-c", str(config_file), "-o", str(outfile)],
    )
    assert result.exit_code == 0
    assert "lorentz.c" in result.stdout
    assert "lorentz" in result.stdout
    assert "stiff_states=['x', 'y']" in result.stdout
    assert outfile.is_file()
    code = outfile.read_text()
    assert "hybrid_rush_larsen" in code
    outfile.unlink()


@pytest.mark.parametrize("args", [["-f", "none"], ["--format", "none"]])
def test_ode2c_passes_the_format_flag_on(args, odefile):
    with mock.patch("gotranx.cli.gotran2c.main") as main:
        result = runner.invoke(gotranx.cli.app, ["ode2c", str(odefile), *args])
    assert result.exit_code == 0, result.stdout
    assert main.call_args.kwargs["format"] == gotranx.codegen.CFormat.none


def test_ode2c_passes_the_format_from_the_config_file_on(odefile, config_file):
    # config_file sets [tool.gotranx.c] format = "none"
    with mock.patch("gotranx.cli.gotran2c.main") as main:
        result = runner.invoke(gotranx.cli.app, ["ode2c", str(odefile), "-c", str(config_file)])
    assert result.exit_code == 0, result.stdout
    assert main.call_args.kwargs["format"] == gotranx.codegen.CFormat.none


def test_ode2cpp(odefile, all_schemes):
    outfile = odefile.with_suffix(".hpp")
    result = runner.invoke(
        gotranx.cli.app, ["ode2cpp", str(odefile), "-o", str(outfile)] + all_schemes
    )
    assert result.exit_code == 0, result.stdout
    assert "lorentz.hpp" in result.stdout
    code = outfile.read_text()
    assert "namespace lorentz" in code
    for scheme in gotranx.schemes.Scheme:
        assert scheme.value in code
    outfile.unlink()


def test_ode2cpp_namespace_and_float_type(odefile):
    outfile = odefile.with_suffix(".hpp")
    result = runner.invoke(
        gotranx.cli.app,
        ["ode2cpp", str(odefile), "-o", str(outfile), "--namespace", "lz", "--float-type", "float"],
    )
    assert result.exit_code == 0, result.stdout
    code = outfile.read_text()
    assert "namespace lz" in code
    assert "double" not in code
    outfile.unlink()


def test_ode2cpp_namespace_flag_wins_over_the_config_file(odefile, tmp_path):
    # A namespace is per model, so an explicit --namespace must not be overridden by a
    # project-wide config file
    config = tmp_path / "pyproject.toml"
    config.write_text('[tool.gotranx.cpp]\nnamespace = "cfg"\n')
    with mock.patch("gotranx.cli.gotran2cpp.main") as main:
        result = runner.invoke(
            gotranx.cli.app, ["ode2cpp", str(odefile), "-c", str(config), "--namespace", "mine"]
        )
    assert result.exit_code == 0, result.stdout
    assert main.call_args.kwargs["namespace"] == "mine"


@pytest.mark.parametrize("command", ["ode2cpp", "ode2cuda"])
def test_an_invalid_namespace_is_a_usage_error(command, odefile, tmp_path):
    # A one-line error naming the option, not a traceback
    result = runner.invoke(
        gotranx.cli.app,
        [command, str(odefile), "-o", str(tmp_path / "out"), "--namespace", "1abc"],
    )
    assert result.exit_code == 2
    output = strip_ansi(result.output)
    assert "Invalid value for --namespace" in output
    assert "'1abc' is not a valid C++ namespace" in output
    assert not (tmp_path / "out.hpp").exists() and not (tmp_path / "out.cuh").exists()


def test_ode2cpp_config_file(odefile, tmp_path):
    config = tmp_path / "pyproject.toml"
    config.write_text(
        dedent(
            """
            [tool.gotranx.cpp]
            namespace = "cfg"
            float_type = "float"
            format = "none"
            to = ".h"
            """
        )
    )
    with mock.patch("gotranx.cli.gotran2cpp.main") as main:
        result = runner.invoke(gotranx.cli.app, ["ode2cpp", str(odefile), "-c", str(config)])
    assert result.exit_code == 0, result.stdout
    kwargs = main.call_args.kwargs
    assert kwargs["namespace"] == "cfg"
    assert kwargs["float_type"] == gotranx.codegen.FloatType.float
    assert kwargs["format"] == gotranx.codegen.CFormat.none
    assert kwargs["suffix"] == ".h"


def test_ode2cuda(odefile, all_schemes):
    outfile = odefile.with_suffix(".cuh")
    result = runner.invoke(
        gotranx.cli.app, ["ode2cuda", str(odefile), "-o", str(outfile)] + all_schemes
    )
    assert result.exit_code == 0, result.stdout
    assert "lorentz.cuh" in result.stdout
    code = outfile.read_text()
    assert "namespace lorentz" in code
    for scheme in gotranx.schemes.Scheme:
        assert scheme.value in code
    outfile.unlink()


def test_ode2cuda_namespace_and_float_type(odefile):
    outfile = odefile.with_suffix(".cuh")
    result = runner.invoke(
        gotranx.cli.app,
        [
            "ode2cuda",
            str(odefile),
            "-o",
            str(outfile),
            "--namespace",
            "lz",
            "--float-type",
            "float",
        ],
    )
    assert result.exit_code == 0, result.stdout
    code = outfile.read_text()
    assert "namespace lz" in code
    assert "double" not in code
    outfile.unlink()


def test_ode2cuda_namespace_flag_wins_over_the_config_file(odefile, tmp_path):
    # A namespace is per model, so an explicit --namespace must not be overridden by a
    # project-wide config file
    config = tmp_path / "pyproject.toml"
    config.write_text('[tool.gotranx.cuda]\nnamespace = "cfg"\n')
    with mock.patch("gotranx.cli.gotran2cuda.main") as main:
        result = runner.invoke(
            gotranx.cli.app, ["ode2cuda", str(odefile), "-c", str(config), "--namespace", "mine"]
        )
    assert result.exit_code == 0, result.stdout
    assert main.call_args.kwargs["namespace"] == "mine"


def test_ode2cuda_config_file(odefile, tmp_path):
    config = tmp_path / "pyproject.toml"
    config.write_text(
        dedent(
            """
            [tool.gotranx.cuda]
            namespace = "cfg"
            float_type = "float"
            format = "none"
            to = ".h"
            """
        )
    )
    with mock.patch("gotranx.cli.gotran2cuda.main") as main:
        result = runner.invoke(gotranx.cli.app, ["ode2cuda", str(odefile), "-c", str(config)])
    assert result.exit_code == 0, result.stdout
    kwargs = main.call_args.kwargs
    assert kwargs["namespace"] == "cfg"
    assert kwargs["float_type"] == gotranx.codegen.FloatType.float
    assert kwargs["format"] == gotranx.codegen.CFormat.none
    assert kwargs["suffix"] == ".h"


def test_ode2julia_config_file(odefile, config_file):
    outfile = odefile.with_suffix(".jl")
    result = runner.invoke(
        gotranx.cli.app,
        ["ode2julia", str(odefile), "-c", str(config_file), "-o", str(outfile)],
    )
    assert result.exit_code == 0
    assert "lorentz.jl" in result.stdout
    assert "lorentz" in result.stdout
    assert "stiff_states=['x', 'y']" in result.stdout
    assert outfile.is_file()
    code = outfile.read_text()
    assert "hybrid_rush_larsen" in code
    outfile.unlink()


@pytest.mark.parametrize("pdf", [True, False])
def test_ode2md(odefile, pdf):
    outfile = odefile.with_suffix(".md")

    args = ["ode2md", str(odefile), "-o", str(outfile)]
    import shutil

    pandoc = shutil.which("pandoc")
    if pdf:
        if pandoc is not None:
            args.append("--pdf")
        else:
            pytest.skip("pandoc not installed")
    result = runner.invoke(
        gotranx.cli.app,
        args,
    )
    assert result.exit_code == 0
    assert f"Wrote {outfile}" in result.stdout
    assert outfile.is_file()

    content = outfile.read_text()
    assert "# lorentz" in content
    assert "## Component: My component" in content
    assert "| `sigma` | $12.0$ | - | Some description |" in content
    assert "\\frac{d x}{dt} &= \\sigma \\cdot \\left(- x + y\\right) \\\\" in content

    outfile.unlink()
    if pdf:
        pdf_file = odefile.with_suffix(".pdf")
        assert f"Wrote {pdf_file}" in result.stdout
        assert pdf_file.is_file()
        pdf_file.unlink()


def test_cli_ode2mtk(odefile):
    outfile = odefile.with_suffix(".jl")
    result = runner.invoke(
        gotranx.cli.app,
        ["ode2mtk", str(odefile), "-o", str(outfile)],
    )
    assert result.exit_code == 0
    assert outfile.is_file()
    text = outfile.read_text()
    assert "@named lorentz" in text
    assert "observed =" in text
    outfile.unlink()


# CSE only shows up in the generated code as the temporaries it factors out.
# lorentz is too small to share anything, so the `--cse/--no-cse` tests use a
# model whose linearized expressions actually overlap.
CSE_TEMPORARY = "_linearization_temp_"


@pytest.fixture(scope="module")
def sharing_odefile():
    """A bundled model whose states share subexpressions after linearization."""
    return here / "odefiles" / "beeler_reuter_1977.ode"


@pytest.mark.parametrize("flag, expect_temporaries", [("--cse", True), ("--no-cse", False)])
def test_ode2py_cse_flag_controls_the_temporaries(
    flag, expect_temporaries, sharing_odefile, tmp_path
):
    outfile = tmp_path / "beeler_reuter.py"
    result = runner.invoke(
        gotranx.cli.app,
        [
            "ode2py",
            str(sharing_odefile),
            "-v",
            "-o",
            str(outfile),
            "--scheme",
            "generalized_rush_larsen",
            flag,
            "-f",
            "none",
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert f"cse={expect_temporaries}" in result.stdout

    code = outfile.read_text()
    assert (CSE_TEMPORARY in code) is expect_temporaries, (
        f"{flag} emitted the wrong temporaries: "
        f"{CSE_TEMPORARY} {'present' if CSE_TEMPORARY in code else 'absent'}"
    )


def test_ode2py_cse_is_on_by_default(sharing_odefile, tmp_path):
    outfile = tmp_path / "beeler_reuter.py"
    result = runner.invoke(
        gotranx.cli.app,
        [
            "ode2py",
            str(sharing_odefile),
            "-o",
            str(outfile),
            "--scheme",
            "generalized_rush_larsen",
            "-f",
            "none",
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert CSE_TEMPORARY in outfile.read_text()


@pytest.mark.parametrize(
    "command, suffix", [("ode2c", ".h"), ("ode2julia", ".jl"), ("ode2ufl", ".py")]
)
def test_cse_flag_reaches_the_other_backends(command, suffix, sharing_odefile, tmp_path):
    outfile = tmp_path / f"beeler_reuter{suffix}"
    result = runner.invoke(
        gotranx.cli.app,
        [
            command,
            str(sharing_odefile),
            "-v",
            "-o",
            str(outfile),
            "--scheme",
            "generalized_rush_larsen",
            "--no-cse",
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "cse=False" in result.stdout
    assert CSE_TEMPORARY not in outfile.read_text()


def test_cse_can_be_set_from_the_config_file(sharing_odefile, tmp_path):
    config = tmp_path / "pyproject.toml"
    config.write_text(
        dedent(
            """
            [tool.gotranx]
            scheme = ["generalized_rush_larsen"]
            cse = false

            [tool.gotranx.python]
            format = "none"
            """
        )
    )
    outfile = tmp_path / "beeler_reuter.py"
    result = runner.invoke(
        gotranx.cli.app,
        ["ode2py", str(sharing_odefile), "-c", str(config), "-o", str(outfile)],
    )
    assert result.exit_code == 0, result.stdout
    assert CSE_TEMPORARY not in outfile.read_text()


@pytest.mark.parametrize("bad", ['"none"', '"joint"', '"per_state"', "1"])
def test_a_non_boolean_cse_in_the_config_file_is_rejected(bad, sharing_odefile, tmp_path):
    """`cse` used to name a strategy (`"joint"` / `"per_state"` / `"none"`).
    Config values bypass typer's own validation, so a stale `cse = "none"` --
    the spelling that used to mean *no* CSE -- would otherwise be truthy and
    silently turn CSE on, which is the opposite of what it asks for. It has to
    fail loudly instead.
    """
    config = tmp_path / "pyproject.toml"
    config.write_text(
        dedent(
            f"""
            [tool.gotranx]
            scheme = ["generalized_rush_larsen"]
            cse = {bad}
            """
        )
    )
    result = runner.invoke(
        gotranx.cli.app,
        ["ode2py", str(sharing_odefile), "-c", str(config), "-o", str(tmp_path / "out.py")],
    )
    assert result.exit_code != 0
    # The message goes to stderr, which `result.output` includes.
    assert "Invalid value for cse" in result.output


@pytest.mark.parametrize("format", gotranx.codegen.PythonFormat)
def test_gotran2ufl(format, odefile, all_schemes):
    outfile = odefile.with_suffix(".py")

    stiff_states = ["-s", "x", "-s", "y", "-s", "w"]

    result = runner.invoke(
        gotranx.cli.app,
        ["ode2ufl", str(odefile), "-v", "-o", str(outfile), "-f", format.value]
        + all_schemes
        + stiff_states,
    )
    assert result.exit_code == 0
    assert "lorentz.py" in result.stdout
    assert "lorentz" in result.stdout
    if format != gotranx.codegen.PythonFormat.none:
        assert "Applying formatter" in result.stdout
        assert format.value in result.stdout

    assert outfile.is_file()

    code = outfile.read_text()
    for scheme in gotranx.schemes.Scheme:
        assert scheme.value in code

    assert "rhs" in code
    assert "import ufl" in code
    assert "init_state_values" in code
    assert "init_parameter_values" in code
    assert "monitor_index" in code
    assert "state_index" in code
    assert "parameter_index" in code

    outfile.unlink()


def test_ode2ufl_config_file(odefile, config_file):
    outfile = odefile.with_suffix(".py")
    result = runner.invoke(
        gotranx.cli.app,
        ["ode2ufl", str(odefile), "-c", str(config_file), "-o", str(outfile)],
    )
    assert result.exit_code == 0
    assert "lorentz.py" in result.stdout
    assert "lorentz" in result.stdout
    assert "stiff_states=['x', 'y']" in result.stdout
    assert "Applying formatter" in result.stdout
    assert "ruff" in result.stdout
    assert outfile.is_file()

    code = outfile.read_text()
    assert "hybrid_rush_larsen" in code
    assert "import ufl" in code
    outfile.unlink()


# A gate rate with a removable pole at V = -10 and nothing else conditional,
# so any branch in the generated code can only be the singularity guard.
GATE_RATE_ODE = dedent(
    """
    parameters(C=1.0)
    states("Membrane", V=-80.0)
    expressions("Membrane")
    alpha_n = (V + 10)/(exp((V + 10)/10) - 1)
    dV_dt = -alpha_n*(V + 77)/C
    """
)


@pytest.fixture
def gate_rate_odefile(tmp_path):
    path = tmp_path / "gate_rate.ode"
    path.write_text(GATE_RATE_ODE)
    return path


@pytest.mark.parametrize(
    "flags, expect_guard",
    [([], True), (["--remove-singularities"], True), (["--no-remove-singularities"], False)],
)
def test_ode2py_remove_singularities_flag(flags, expect_guard, gate_rate_odefile, tmp_path):
    outfile = tmp_path / "gate_rate.py"
    result = runner.invoke(
        gotranx.cli.app,
        ["ode2py", str(gate_rate_odefile), "-o", str(outfile), "-f", "none", *flags],
    )
    assert result.exit_code == 0, result.stdout
    assert ("numpy.where" in outfile.read_text()) is expect_guard


@pytest.mark.parametrize(
    "command, suffix, marker",
    [("ode2c", ".h", "?"), ("ode2julia", ".jl", "?"), ("ode2ufl", ".py", "conditional")],
)
def test_remove_singularities_flag_reaches_the_other_backends(
    command, suffix, marker, gate_rate_odefile, tmp_path
):
    for flags, expect_guard in (([], True), (["--no-remove-singularities"], False)):
        outfile = tmp_path / f"gate_rate{suffix}"
        result = runner.invoke(
            gotranx.cli.app, [command, str(gate_rate_odefile), "-o", str(outfile), *flags]
        )
        assert result.exit_code == 0, result.stdout
        assert (marker in outfile.read_text()) is expect_guard, (command, flags)


@pytest.mark.parametrize("bad", ['"false"', '"no"', "0"])
def test_remove_singularities_rejects_a_non_boolean_in_the_config_file(
    bad, gate_rate_odefile, tmp_path
):
    """In a config file `remove_singularities = "false"` is a non-empty string,
    hence truthy, and would silently guard -- the opposite of what it says."""
    config = tmp_path / "config.toml"
    config.write_text(f"[tool.gotranx]\nremove_singularities = {bad}\n")
    result = runner.invoke(
        gotranx.cli.app,
        ["ode2py", str(gate_rate_odefile), "-o", str(tmp_path / "out.py"), "-c", str(config)],
    )
    assert result.exit_code != 0
    # The message goes to stderr, which `result.output` includes.
    assert "Invalid value for remove_singularities" in result.output


# Finding the configuration file: the nearest pyproject.toml, from the current directory up,
# that has a [tool.gotranx] table.


@pytest.fixture
def no_black(monkeypatch):
    """Make `import black` fail, as without the `formatters` extra."""
    import sys

    monkeypatch.setitem(sys.modules, "black", None)
    monkeypatch.setitem(sys.modules, "black.files", None)


def test_the_cli_runs_without_black(no_black, odefile, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    outfile = tmp_path / "model.jl"
    result = runner.invoke(gotranx.cli.app, ["ode2julia", str(odefile), "-o", str(outfile)])
    assert result.exit_code == 0, result.output
    assert outfile.is_file()


def test_read_config_finds_a_pyproject_in_a_parent_directory(no_black, tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text("[tool.gotranx]\ndelta = 0.5\n")
    (tmp_path / "src" / "models").mkdir(parents=True)
    monkeypatch.chdir(tmp_path / "src" / "models")
    assert gotranx.cli.utils.read_config(None) == {"delta": 0.5}


def test_read_config_takes_the_nearest_pyproject_with_a_gotranx_table(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text("[tool.gotranx]\ndelta = 0.5\n")
    package = tmp_path / "package"
    package.mkdir()
    monkeypatch.chdir(package)
    # A pyproject.toml without the table holds no configuration, so the search goes on.
    (package / "pyproject.toml").write_text("[project]\nname = 'package'\n")
    assert gotranx.cli.utils.read_config(None) == {"delta": 0.5}
    (package / "pyproject.toml").write_text("[tool.gotranx]\ndelta = 0.25\n")
    assert gotranx.cli.utils.read_config(None) == {"delta": 0.25}


def test_read_config_reports_a_pyproject_it_cannot_parse(tmp_path, monkeypatch, capsys):
    (tmp_path / "pyproject.toml").write_text("[tool.gotranx\n")
    monkeypatch.chdir(tmp_path)
    assert gotranx.cli.utils.read_config(None) == {}
    assert "Could not read configuration file" in capsys.readouterr().out


def _cytozoo_run(tmp_path, args, config=None):
    from test_cytozoo_codegen import SIMPLE_ODE

    ode = tmp_path / "simple.ode"
    ode.write_text(SIMPLE_ODE)
    out = tmp_path / "out"
    cmd = ["ode2cytozoo", str(ode), "-o", str(out), *args]
    if config is not None:
        cfg = tmp_path / "pyproject.toml"
        cfg.write_text("[tool.gotranx.cytozoo]\n" + config)
        cmd += ["-c", str(cfg)]
    result = runner.invoke(gotranx.cli.app, cmd)
    code = (tmp_path / "out.jl").read_text() if (tmp_path / "out.jl").exists() else None
    return result, code


def test_cli_supertype_and_no_potential(tmp_path):
    result, code = _cytozoo_run(
        tmp_path, ["--supertype", "CytoZoo.AbstractCellModel", "--no-potential"]
    )
    assert result.exit_code == 0, result.output
    assert "<: CytoZoo.AbstractCellModel" in code
    assert "transmembrane_potential_index" not in code


def test_cli_v_name_with_no_potential_is_an_error(tmp_path):
    result, _ = _cytozoo_run(tmp_path, ["--v-name", "v", "--no-potential"])
    assert result.exit_code != 0
    assert "--no-potential" in strip_ansi(result.output)


def test_config_supertype_and_no_potential(tmp_path):
    result, code = _cytozoo_run(
        tmp_path, [], config='supertype = "CytoZoo.AbstractCellModel"\nno_potential = true\n'
    )
    assert result.exit_code == 0, result.output
    assert "<: CytoZoo.AbstractCellModel" in code
    assert "transmembrane_potential_index" not in code


def test_config_v_name_with_cli_no_potential_is_an_error(tmp_path):
    result, _ = _cytozoo_run(tmp_path, ["--no-potential"], config='v_name = "v"\n')
    assert result.exit_code != 0
    assert "--no-potential" in strip_ansi(result.output)


def test_cli_v_name_with_config_no_potential_is_an_error(tmp_path):
    result, _ = _cytozoo_run(tmp_path, ["--v-name", "v"], config="no_potential = true\n")
    assert result.exit_code != 0
    assert "--no-potential" in strip_ansi(result.output)


def test_config_no_potential_must_be_a_bool(tmp_path):
    result, _ = _cytozoo_run(tmp_path, [], config='no_potential = "true"\n')
    assert result.exit_code != 0
    assert "no_potential" in result.output


def test_config_wins_over_cli_supertype(tmp_path):
    result, code = _cytozoo_run(tmp_path, ["--supertype", "A"], config='supertype = "B"\n')
    assert result.exit_code == 0, result.output
    assert "<: B" in code


CHAIN_ODE = Path(__file__).parent / "odefiles" / "markov_chain.ode"


def test_parse_conservation_groups():
    from gotranx.cli.utils import parse_conservation_groups

    assert parse_conservation_groups(" a, b ;c,d;") == [["a", "b"], ["c", "d"]]
    assert parse_conservation_groups(None) is None


def test_ode2py_with_conservation_groups(tmp_path):
    outfile = tmp_path / "chain.py"
    result = runner.invoke(
        gotranx.cli.app,
        [
            "ode2py",
            str(CHAIN_ODE),
            "-o",
            str(outfile),
            "--scheme",
            "conservative_rush_larsen_2",
            "--conservation-groups",
            "O,I,C1,C2,C3",
        ],
    )
    assert result.exit_code == 0, result.output
    assert 'conservation_groups = [["C1", "C2", "C3", "I", "O"]]' in outfile.read_text()


def test_ode2py_refuses_a_group_that_does_not_conserve(tmp_path):
    result = runner.invoke(
        gotranx.cli.app,
        [
            "ode2py",
            str(CHAIN_ODE),
            "-o",
            str(tmp_path / "chain.py"),
            "--scheme",
            "conservative_rush_larsen",
            "--conservation-groups",
            "C1,C2",
        ],
    )
    assert result.exit_code != 0
    assert "do not sum to zero" in str(result.exception)


@pytest.mark.parametrize("command, suffix", [("ode2c", ".h"), ("ode2ufl", ".py")])
def test_c_and_ufl_take_the_conservative_scheme(command, suffix, tmp_path):
    outfile = tmp_path / f"chain{suffix}"
    result = runner.invoke(
        gotranx.cli.app,
        [
            command,
            str(CHAIN_ODE),
            "-o",
            str(outfile),
            "--scheme",
            "conservative_rush_larsen",
            "--conservation-groups",
            "C1,C2,C3,I,O",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "conservation_groups" in outfile.read_text()


@pytest.mark.parametrize(
    "value", ['"O,I,C1,C2,C3"', '[["O", "I", "C1", "C2", "C3"]]'], ids=["string", "list"]
)
def test_conservation_groups_from_the_config(value, tmp_path):
    cfg = tmp_path / "pyproject.toml"
    cfg.write_text(f"[tool.gotranx]\nconservation_groups = {value}\n")
    outfile = tmp_path / "chain.py"
    result = runner.invoke(
        gotranx.cli.app,
        [
            "ode2py",
            str(CHAIN_ODE),
            "-o",
            str(outfile),
            "--scheme",
            "conservative_rush_larsen",
            "-c",
            str(cfg),
        ],
    )
    assert result.exit_code == 0, result.output
    assert 'conservation_groups = [["C1", "C2", "C3", "I", "O"]]' in outfile.read_text()


def test_conservation_groups_option():
    from gotranx.cli.utils import conservation_groups_option

    assert conservation_groups_option({}, "a,b;c,d") == [["a", "b"], ["c", "d"]]
    assert conservation_groups_option({}, None) is None
    assert conservation_groups_option({"conservation_groups": "x,y"}, "a,b") == [["x", "y"]]
    assert conservation_groups_option({"conservation_groups": [["x", "y"]]}, None) == [["x", "y"]]
