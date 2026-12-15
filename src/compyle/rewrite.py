import ctypes
import enum

from mlir import ir
from mlir.dialects import arith, func
from mlir.rewrite import RewritePatternSet, apply_patterns_and_fold_greedily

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


# https://docs.python.org/3/c-api/typeobj.html#c.PyTypeObject.tp_richcompare
PyObject_RichCompare_Opid: dict = {
    # $ grep -ri 'Rich comparison opcodes ' ../cpython -nA6
    # ../cpython/Include/object.h:651:/* Rich comparison opcodes */
    # py.lt_op: 0,  # ../cpython/Include/object.h-652-#define Py_LT 0
    # py.le_op: 1,  # ../cpython/Include/object.h-653-#define Py_LE 1
    # py.eq_op: 2,  # ../cpython/Include/object.h-654-#define Py_EQ 2
    # py.ne_op: 3,  # ../cpython/Include/object.h-655-#define Py_NE 3
    # py.gt_op: 4,  # ../cpython/Include/object.h-656-#define Py_GT 4
    # py.ge_op: 5,  # ../cpython/Include/object.h-657-#define Py_GE 5
}


def lower_magic_to_func(op, rewriter):
    """python.__add__(%a, %b) becomes func.call @PyNumber_Add(%a, %b)"""
    match op:
        case py.Python.Operation(cpython_name=name, cpython_args=args):
            with rewriter.ip:
                call = func.CallOp(
                    [op.result.type],
                    name,
                    [getattr(op, arg) for arg in args],
                    loc=op.location,
                )
            rewriter.replace_op(op, call)
            return False  # rewrite succeeded
    return True  # no rewrite


def convert_py_magics_to_func(module_op, pass_):
    print("Running convert-py-magics-to-func", flush=True)
    patterns = RewritePatternSet()
    for op in py.Python.operations:
        patterns.add(op, lower_magic_to_func)
    apply_patterns_and_fold_greedily(module_op, patterns.freeze())


def lower_pyobject_to_llvm(op, rewriter):
    """python.__add__(%a, %b) becomes func.call @PyNumber_Add(%a, %b)"""
    match op:
        case py.PyObject():
            ...
        case py.ConstantOp():
            ...
    return True  # no rewrite


def convert_py_object_to_llvm(module_op, pass_):
    print("Running convert-py-magics-to-func", flush=True)
    patterns = RewritePatternSet()
    patterns.add(py.PyObject, lower_pyobject_to_llvm)
    patterns.add(py.ConstantOp, lower_pyobject_to_llvm)
    apply_patterns_and_fold_greedily(module_op, patterns.freeze())
