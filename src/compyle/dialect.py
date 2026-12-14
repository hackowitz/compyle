from mlir import ir
from mlir.dialects.ext import Dialect, Operand, Result


class Python(Dialect, name="py"): ...


class PyObject(Python.Type, name="object"): ...


class IntType(Python.Type, name="int"): ...


class ConstantOp(Python.Operation, name="constant"):
    value: ir.StringAttr
    result: Result[PyObject]


class ConstIntOp(Python.Operation, name="constint"):
    """I will die before I stop making opaque puns."""

    value: ir.StringAttr
    result: Result[PyObject]


class AddIOp(Python.Operation, name="addi"):
    lhs: Operand[IntType]
    rhs: Operand[IntType]
    result: Result[IntType]


class MulIOp(Python.Operation, name="muli"):
    lhs: Operand[IntType]
    rhs: Operand[IntType]
    result: Result[IntType]


class ShLIOp(Python.Operation, name="shl"):
    lhs: Operand[IntType]
    rhs: Operand[IntType]
    result: Result[IntType]


class XOrIOp(Python.Operation, name="xor"):
    lhs: Operand[IntType]
    rhs: Operand[IntType]
    result: Result[IntType]


class ShRIOp(Python.Operation, name="shr"):
    lhs: Operand[IntType]
    rhs: Operand[IntType]
    result: Result[IntType]


class AndIOp(Python.Operation, name="and"):
    lhs: Operand[IntType]
    rhs: Operand[IntType]
    result: Result[IntType]


# %% Cast python objects to and from MLIR primitives


class BigIntToI64(Python.Operation, name="to_i64"):
    input: Operand[PyObject]
    result: Result[ir.IntegerType]
