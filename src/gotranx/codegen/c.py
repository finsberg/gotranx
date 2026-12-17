from __future__ import annotations
import enum
import typing
import structlog
from sympy.printing.c import C99CodePrinter
from sympy.codegen.ast import Assignment
import sympy

from ..ode import ODE
from .. import templates
from .base import CodeGenerator, Func, RHSArgument, SchemeArgument

logger = structlog.get_logger()


class Format(str, enum.Enum):
    clang_format = "clang-format"
    none = "none"


def get_formatter(format: Format) -> typing.Callable[[str], str]:
    if format == Format.none:
        return lambda x: x
    elif format == Format.clang_format:
        # Do not use clang_format on Windows
        import platform

        if platform.system() == "Windows":
            logger.warning("Cannot apply clang-format on Windows")
            return lambda x: x
        try:
            import clang_format_docs
        except ImportError:
            logger.warning("Cannot apply clang-format, please install 'clang-format-docs'")
            return lambda x: x
        else:
            return clang_format_docs.clang_format_str
    else:
        raise ValueError(f"Unknown format: {format}")


def _is_integer_division(expr: sympy.Expr) -> bool:
    """True if `expr` is built from integers only and contains a division."""
    if not all(isinstance(atom, sympy.Rational) for atom in expr.atoms()):
        return False
    return any(
        isinstance(node, sympy.Pow) and node.exp.is_negative
        for node in sympy.preorder_traversal(expr)
    )


def bool_to_int(expr: str) -> str:
    return expr.replace("false", "0").replace("true", "1")


class GotranCCodePrinter(C99CodePrinter):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._settings["contract"] = False

    def _print_Float(self, flt):
        return self._print(str(float(flt)))

    def _print_Mul(self, expr, **kwargs):
        # The parser keeps expressions unevaluated, so `1/3` in an .ode file becomes
        # Mul(1, Pow(3, -1)), which the C printer writes as `1/3`: an integer division
        # in C (0). A division of integers only is evaluated to a Rational first,
        # which is printed as a floating-point division (`1.0/3.0`).
        if _is_integer_division(expr):
            evaluated = expr.doit()
            if evaluated != expr:
                return self._print(evaluated)
        return super()._print_Mul(expr, **kwargs)

    def _print_Piecewise(self, expr):
        if isinstance(expr.args[0][0], Assignment):
            result = []
            lhs = super()._print(expr.args[0][0].lhs)
            result.append(f"{super()._print(lhs)} = ")
            all_lsh_equal = True
            for arg in expr.args:
                result.append(f"({super()._print(arg[1])}) ? ")
                result.append(f"{super()._print(arg[0].rhs)}")
                result.append(" : ")
                all_lsh_equal = all_lsh_equal and super()._print(arg[0].lhs) == lhs

            assert all_lsh_equal, "All assignments in Piecewise must have the same lhs"

            if super()._print(arg[1]) == "true":
                result = result[:-3]
                result.append(f"{super()._print(arg[0].rhs)}")
            else:
                raise ValueError("Last condition in Piecewise must be True")

            result.append(";")
            value = "".join(result)
        else:
            value = bool_to_int(super()._print_Piecewise(expr))

        return value


class CCodeGenerator(CodeGenerator):
    #: The floating point type of every state, parameter, value and local
    float_type = "double"
    #: How a pointer argument is declared free of aliasing
    restrict = "__restrict"
    # Derived from float_type and restrict in __init__, unless a subclass sets them itself
    variable_prefix = "const double "
    missing_variables_argument = "const double *__restrict missing_variables"

    def __init__(
        self, ode: ODE, format: Format = Format.clang_format, remove_unused: bool = False
    ) -> None:
        super().__init__(ode, remove_unused=remove_unused)
        if not self._overridden("variable_prefix"):
            self.variable_prefix = f"const {self.float_type} "
        if not self._overridden("missing_variables_argument"):
            self.missing_variables_argument = (
                f"const {self.float_type} *{self.restrict} missing_variables"
            )
        self._printer = GotranCCodePrinter()
        setattr(self, "_formatter", get_formatter(format=format))

    @property
    def printer(self):
        return self._printer

    @property
    def template(self):
        return templates.c

    def _overridden(self, name: str) -> bool:
        """Whether a subclass of CCodeGenerator sets the class attribute `name` itself."""
        for cls in type(self).__mro__:
            if cls is CCodeGenerator:
                return False
            if name in vars(cls):
                return True
        return False

    def _init_value_kwargs(self) -> dict[str, typing.Any]:
        return {"float_type": self.float_type}

    def _pointer(self, name: str, const: bool = True) -> str:
        prefix = "const " if const else ""
        return f"{prefix}{self.float_type} *{self.restrict} {name}"

    def imports(self) -> str:
        return self._format(
            "\n".join(
                [
                    "#include <math.h>",
                    "#include <string.h>\n",
                ]
            )
        )

    def _rhs_arguments(
        self, order: RHSArgument | str = RHSArgument.stp, const_states: bool = True
    ) -> Func:
        value = RHSArgument.get_value(order)
        argument_dict = {
            "s": self._pointer("states", const=const_states),
            "t": f"const {self.float_type} t",
            "p": self._pointer("parameters"),
        }
        argument_list = [argument_dict[v] for v in value] + [f"{self.float_type}* values"]
        states = sympy.IndexedBase("states", shape=(self.ode.num_states,))
        parameters = sympy.IndexedBase("parameters", shape=(self.ode.num_parameters,))
        values = sympy.IndexedBase("values", shape=(self.ode.num_states,))

        return Func(
            arguments=argument_list,
            states=states,
            parameters=parameters,
            values=values,
            values_type="",
        )

    def _scheme_arguments(
        self,
        order: SchemeArgument | str = SchemeArgument.stdp,
        const_states: bool = True,
    ) -> Func:
        value = SchemeArgument.get_value(order)
        argument_dict = {
            "s": self._pointer("states", const=const_states),
            "t": f"const {self.float_type} t",
            "d": f"const {self.float_type} dt",
            "p": self._pointer("parameters"),
        }
        argument_list = [argument_dict[v] for v in value] + [f"{self.float_type}* values"]
        states = sympy.IndexedBase("states", shape=(self.ode.num_states,))
        parameters = sympy.IndexedBase("parameters", shape=(self.ode.num_parameters,))
        values = sympy.IndexedBase("values", shape=(self.ode.num_states,))

        return Func(
            arguments=argument_list,
            states=states,
            parameters=parameters,
            values=values,
            values_type="",
        )
