from mlir import ir
from mlir.dialects.ext import Dialect, Operand, Result


class Python(Dialect, name="python"): ...


class PyObject(Python.Type, name="object"): ...


class IntType(Python.Type, name="int"): ...


class ConstantOp(Python.Operation, name="constant"):
    value: ir.StringAttr  # TODO: APInt
    result: Result[IntType]


class AddIOp(Python.Operation, name="addi"):
    lhs: Operand[IntType]
    rhs: Operand[IntType]
    result: Result[IntType]


class MulIOp(Python.Operation, name="muli"):
    lhs: Operand[IntType]
    rhs: Operand[IntType]
    result: Result[IntType]
