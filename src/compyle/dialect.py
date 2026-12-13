from mlir import ir
from mlir.dialects.ext import Dialect, Operand, Result

class Int(Dialect, name="pyint"):
    pass


class IntType(Int.Type, name="int"):
    pass


class ConstantOp(Int.Operation, name="constant"):
    value: ir.StringAttr  # TODO: APInt
    result: Result[IntType]

    # def __init__(self, value: int | str, *, result=None, loc=None, ip=None):
    #     super().__init__(
    #         value=ir.StringAttr.get(str(value)),
    #         result=IntType.get() if result is None else result,
    #         loc=loc,
    #         ip=ip,
    #     )


class AddIOp(Int.Operation, name="addi"):
    lhs: Operand[IntType]
    rhs: Operand[IntType]
    result: Result[IntType]


class MulIOp(Int.Operation, name="muli"):
    lhs: Operand[IntType]
    rhs: Operand[IntType]
    result: Result[IntType]
