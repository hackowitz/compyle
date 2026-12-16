import ast

from mlir import ir
from mlir.dialects import arith, func, llvm
from mlir.rewrite import (
    RewritePatternSet,
    TypeConverter,
    ConversionTarget,
    ConversionConfig,
    RewritePatternSet,
    apply_patterns_and_fold_greedily,
    apply_partial_conversion,
)

from . import dialect as py

I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1


# as in https://docs.python.org/3/c-api/
# or `$ grep -r 'PyAPI_FUNC' ../cpython --include "abstract.h"`
BUILTINS = {}


def defining_op(value):
    """Return the producing OpView, or None for a block argument."""
    if isinstance(value, ir.BlockArgument):
        return None
    return value.owner.opview


def lower_literal_to_i64(op, rewriter):
    """Rewrite to_i64(int_constant(...)) to an arith.constant."""

    # Check the result type before producing an i64 replacement.
    if op.result.type != i64:
        return False
    assume = defining_op(op.input)
    if not isinstance(assume, py.AssumeIntOp):
        return False
    literal = defining_op(assume.input)
    if not isinstance(literal, py.IntConstantOp):
        return False

    value = int(ir.StringAttr(literal.value).value)

    if not I64_MIN <= value <= I64_MAX:
        return False

    i64 = ir.IntegerType.get_signless(64)
    with rewriter.ip:
        constant = arith.ConstantOp(
            i64,
            ir.IntegerAttr.get(i64, value),
            loc=op.location,
        )

    rewriter.replace_op(op, constant)


def convert_py_literals_to_arith(module_op, pass_):
    patterns = RewritePatternSet()
    patterns.add(py.IntToI64Op, lower_literal_to_i64)
    apply_patterns_and_fold_greedily(module_op, patterns.freeze())


def lower_magic_to_func(op, adaptor, converter, rewriter):
    """python.AddOp(%a, %b) becomes func.call @PyNumber_Add(%a, %b)"""
    match op:
        case py.Python.Operation(cpython_name=name, cpython_args=args):
            with rewriter.ip:
                print("rewriting", op, flush=True)
                call = func.CallOp(
                    [converter.convert_type(op.result.type)],
                    name,
                    [getattr(op, arg) for arg in args],
                    loc=op.location,
                )
                print("now", call, flush=True)
            rewriter.replace_op(op, call)
            return False  # rewrite succeeded
    return True  # no rewrite


def convert_py_magics_to_func(module_op, pass_):
    # function calls cast py objects to llvm pointers
    pointer = llvm.PointerType.get()
    py_object = py.PyObject.get()
    converter = TypeConverter()
    convert = lambda t: pointer if t == py_object else t  # local to avoid gc
    converter.add_conversion(convert)

    patterns = RewritePatternSet()
    for op in py.Python.operations:
        patterns.add_conversion(op, lower_magic_to_func, converter)
    raise NotImplementedError("fix partial conversion signature")
    apply_partial_conversion(module_op, patterns.freeze())


def lower_py_constant(op, rewriter):
    """Lower an i64-range Python integer literal to PyLong_FromLongLong."""
    try:
        text = ir.StringAttr(op.value).value
        value = ast.literal_eval(text)
    except ValueError, TypeError:
        return True  # Not a supported integer literal.

    if not I64_MIN <= value <= I64_MAX:
        return True  # Needs arbitrary-precision construction.

    i64 = ir.IntegerType.get_signless(64)

    with rewriter.ip:
        number = arith.ConstantOp(
            value=ir.IntegerAttr.get(i64, value), result=i64, loc=op.location
        )
        boxed = func.CallOp(
            [op.result.type],
            "PyLong_FromLongLong",
            [number.result],
            loc=op.location,
        )

    rewriter.replace_op(op, boxed)
    return None  # Rewrite succeeded.


def convert_py_constant_to_arith(module_op, pass_):
    patterns = RewritePatternSet()
    patterns.add(py.ConstantOp, lower_py_constant)
    apply_patterns_and_fold_greedily(module_op, patterns.freeze())


# def convert_py_to_llvm(op, rewriter):
#     ptr_type = llvm.PointerType.get()
#     py_object_type = py.PyObject.get()
#     converter = TypeConverter()


# def convert_py_object_to_llvm(module_op, pass_):
#     patterns = RewritePatternSet()
#     patterns.add(py.ConstantOp, convert_py_to_llvm)
#     apply_patterns_and_fold_greedily(module_op, patterns.freeze())


# def convert_py_object_to_llvm(module_op, pass_):
#     pointer = llvm.PointerType.get()
#     py_object = py.PyObject.get()

#     converter = TypeConverter()
#     converter.add_conversion(lambda t: pointer if t == py_object else t)

#     patterns = RewritePatternSet()
#     # Add conversion patterns here. Each pattern must rebuild its operation
#     # with converted operands and result types:
#     # patterns.add_conversion(py.SomeOp, convert_some_op, converter)

#     target = ConversionTarget()

#     # Once you have patterns for the py operations you want to lower:
#     # target.add_illegal_op(py.SomeOp)

#     config = ConversionConfig()
#     config.build_materializations = False

#     apply_partial_conversion(module_op, target, patterns.freeze(), config)
