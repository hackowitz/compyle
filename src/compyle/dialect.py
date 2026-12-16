import ctypes
from functools import singledispatch

from mlir import ir
from mlir.dialects.ext import Dialect, Operand, Result


class Python(Dialect, name="py"): ...


class PyObject(Python.Type, name="object"): ...


Py_ssize_t = ir.IntegerType[ctypes.sizeof(ctypes.c_ssize_t) * 8]
Py_size_t = ir.IntegerType[ctypes.sizeof(ctypes.c_size_t) * 8]
Int = ir.IntegerType[ctypes.sizeof(ctypes.c_int) * 8]


# %% dynamically create tons of operations

# fmt: off
for returns, name, args in (
    ## PyNumber_*
    (Int, "PyNumber_Check", {"o": PyObject}),
    (PyObject , "PyNumber_Add", {"o1": PyObject, "o2": PyObject}),
    (PyObject , "PyNumber_Subtract", {"o1": PyObject, "o2": PyObject}),
    (PyObject , "PyNumber_Multiply", {"o1": PyObject, "o2": PyObject}),
    (PyObject , "PyNumber_MatrixMultiply", {"o1": PyObject, "o2": PyObject}),
    (PyObject , "PyNumber_FloorDivide", {"o1": PyObject, "o2": PyObject}),
    (PyObject , "PyNumber_TrueDivide", {"o1": PyObject, "o2": PyObject}),
    (PyObject , "PyNumber_Remainder", {"o1": PyObject, "o2": PyObject}),
    (PyObject , "PyNumber_Divmod", {"o1": PyObject, "o2": PyObject}),
    (PyObject , "PyNumber_Power", {"o1": PyObject, "o": PyObject}),
    (PyObject , "PyNumber_Negative", {"o": PyObject}),
    (PyObject , "PyNumber_Positive", {"o": PyObject}),
    (PyObject , "PyNumber_Absolute", {"o": PyObject}),
    (PyObject , "PyNumber_Invert", {"o": PyObject}),
    (PyObject , "PyNumber_Lshift", {"o1": PyObject, "o2": PyObject}),
    (PyObject , "PyNumber_Rshift", {"o1": PyObject, "o2": PyObject}),
    (PyObject , "PyNumber_And", {"o1": PyObject, "o2": PyObject}),
    (PyObject , "PyNumber_Xor", {"o1": PyObject, "o2": PyObject}),
    (PyObject , "PyNumber_Or", {"o1": PyObject, "o2": PyObject}),
    (PyObject , "PyNumber_Index", {"o": PyObject}),
    (Py_ssize_t, "PyNumber_AsSsize_t", {"o": PyObject, "exc": PyObject}),
    (PyObject , "PyNumber_Long", {"o": PyObject}),
    (PyObject , "PyNumber_Float", {"o": PyObject}),
    (PyObject , "PyNumber_InPlaceAdd", {"o1": PyObject, "o2": PyObject}),
    (PyObject , "PyNumber_InPlaceSubtract", {"o1": PyObject, "o2": PyObject}),
    (PyObject , "PyNumber_InPlaceMultiply", {"o1": PyObject, "o2": PyObject}),
    (PyObject , "PyNumber_InPlaceMatrixMultiply", {"o1": PyObject, "o2": PyObject}),
    (PyObject , "PyNumber_InPlaceFloorDivide", {"o1": PyObject}),
    (PyObject , "PyNumber_InPlaceTrueDivide", {"o1": PyObject}),
    (PyObject , "PyNumber_InPlaceRemainder", {"o1": PyObject, "o2": PyObject}),
    (PyObject , "PyNumber_InPlacePower", {"o1": PyObject, "o": PyObject}),
    (PyObject , "PyNumber_InPlaceLshift", {"o1": PyObject, "o2": PyObject}),
    (PyObject , "PyNumber_InPlaceRshift", {"o1": PyObject, "o2": PyObject}),
    (PyObject , "PyNumber_InPlaceAnd", {"o1": PyObject, "o2": PyObject}),
    (PyObject , "PyNumber_InPlaceXor", {"o1": PyObject, "o2": PyObject}),
    (PyObject , "PyNumber_InPlaceOr", {"o1": PyObject, "o2": PyObject}),
    (PyObject , "PyNumber_ToBase", {"n": PyObject, "base": Int}),
    ## TODO: the rest of PyLong_*
    (PyObject, "PyLong_FromLongLong", {"value": ir.IntegerType[64]}),
    (ir.IntegerType[64], "PyLong_AsLongLong", {"value": PyObject}),
    ## TODO: the rest of PyObject_*
    (PyObject, "PyObject_CallNoArgs", {"func": PyObject}),
    (PyObject, "PyObject_Call", {"callable": PyObject}),
    (PyObject, "PyObject_CallObject", {"callable": PyObject}),
    (PyObject, "PyObject_CallFunction", {"callable": PyObject}),
    (PyObject, "PyObject_CallMethod", {"ob": PyObject}),
    (PyObject, "PyObject_CallFunctionObjArgs", {"callable": PyObject}),
    (PyObject, "PyObject_CallMethodObjArgs", {"obj": PyObject, "name": PyObject}),
    (PyObject, "PyObject_Type", {"o": PyObject}),
    (Py_ssize_t, "PyObject_Size", {"o": PyObject}),
    (Py_ssize_t, "PyObject_Length", {"o": PyObject}),
    (PyObject, "PyObject_GetItem", {"o": PyObject, "key": PyObject}),
    (Int, "PyObject_SetItem", {"o": PyObject, "key": PyObject, "v": PyObject}),
    # (Int, "PyObject_DelItemString", {"o": PyObject, const char *key}), # TODO: const char
    (Int, "PyObject_DelItem", {"o": PyObject, "key": PyObject}),
    (PyObject, "PyObject_Format", {"ob": PyObject}),
    (PyObject, "PyObject_GetIter", {"o": PyObject}),
    (PyObject, "PyObject_GetAIter", {"o": PyObject}),
    (Int, "PyObject_IsInstance", {"object": PyObject, "typeorclass": PyObject}),
    (Int, "PyObject_IsSubclass", {"object": PyObject, "typeorclass": PyObject}),
    (PyObject, "PyObject_CallOneArg", {"func": PyObject, "arg": PyObject}),
    (Py_ssize_t, "PyObject_LengthHint", {"o": PyObject, "mlir_unnamed": Py_ssize_t}),
    (Int, "PyObject_Not", {"o": PyObject}),
    
    # TODO: vectorcall
    # (PyObject, "Vectorcall", {"callable": PyObject, "const": PyObject, *args, "nargsf": size_t, "kwnames": PyObject}),
    # (PyObject, "VectorcallMethod", {"callable": PyObject, "const": PyObject, *args, "nargsf": size_t, "kwnames": PyObject}),
    # (PyObject, "VectorcallDict", {"callable": PyObject, "const": PyObject, *args, "nargsf": size_t, "kwargs": PyObjec}),
):
    # fmt: on
    ## define class dynamically
    domain, funcname = name.split("_", maxsplit=1)
    klass = type(
        typename := f"{funcname}Op",
        (Python.Operation,),
        {
            "__annotations__": dict(
                {k: Operand[v] for k, v in args.items()},
                result=Result[returns],
            ),
            "cpython_name": name,
            "cpython_args": tuple(args),
            "cpython_impl": ctypes.cast(
                getattr(ctypes.pythonapi, name, 0),  # default=nullptr
                ctypes.c_void_p,
            ),
        },
        name=funcname.lower(),
    )
    globals()[typename] = klass


# keep the module namespace tidy
del returns, name, args, domain, funcname, typename, klass


class ConstantOp(Python.Operation, name="constant"):
    value: ir.StringAttr
    result: Result[PyObject]


# %% lowering: object -> int -> i64


class PyInt(Python.Type, name="int"): ...


class ConstIntOp(Python.Operation, name="constint"):
    """I will die before I stop making opaque puns."""

    value: ir.StringAttr
    result: Result[PyInt]


class AssumeIntOp(Python.Operation, name="assume_int"):
    # Semantics: the caller has proved that input is an exact Python int.
    # This operation does not itself insert a runtime check.
    input: Operand[PyObject]
    result: Result[PyInt]


class IntToI64Op(Python.Operation, name="int_to_i64"):
    # Semantics: convert a Python int known to fit in signed i64.
    input: Operand[PyInt]
    result: Result[ir.IntegerType]


# %% Cast python objects to and from MLIR primitives


class BigIntToI64(Python.Operation, name="to_i64"):
    input: Operand[PyObject]
    result: Result[ir.IntegerType]
