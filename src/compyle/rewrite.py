from mlir import ir
from mlir.dialects import arith
from mlir.rewrite import RewritePatternSet, apply_patterns_and_fold_greedily

from . import dialect as py

I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1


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
