
from mlir import ir
from mlir.dialects import arith
from mlir.rewrite import RewritePatternSet, apply_patterns_and_fold_greedily

from . import dialect as py


def fold_to_i64(op, rewriter):
    """Rewrite to_i64(int_constant(...)) to an arith.constant."""

    if isinstance(op.input, ir.BlockArgument):
        return False
    producer = op.input.owner.opview
    if not isinstance(producer, py.ConstIntOp):
        return False

    value = int(ir.StringAttr(producer.value).value)
    if not -(1 << 63) <= value < (1 << 63):
        raise ValueError(f"Integer does not fit in i64: {value}")

    i64 = ir.IntegerType.get_signless(64)
    with rewriter.ip:
        constant = arith.ConstantOp(i64, ir.IntegerAttr.get(i64, value), loc=op.location)

    rewriter.replace_op(op, constant)


def convert_py_to_arith(module_op, pass_):
    patterns = RewritePatternSet()
    patterns.add(py.BigIntToI64, fold_to_i64)
    apply_patterns_and_fold_greedily(module_op, patterns.freeze())
