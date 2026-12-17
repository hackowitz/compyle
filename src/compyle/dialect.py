import ctypes
from functools import singledispatch

from mlir import ir
from mlir.dialects.ext import Dialect, Operand, Result, Sequence, Region

class Python(Dialect, name="py"): ...


class PyObject(Python.Type, name="object"): ...


class PyObjectPtr(Python.Type, name="object_ptr"): ...


class PySendResult(Python.Type, name="send_result"): ...


Py_ssize_t = ir.IntegerType[ctypes.sizeof(ctypes.c_ssize_t) * 8]
Py_size_t = ir.IntegerType[ctypes.sizeof(ctypes.c_size_t) * 8]
Int = ir.IntegerType[ctypes.sizeof(ctypes.c_int) * 8]


# %% dynamically create tons of operations

## TODO: different protocols reuse names like check, index, size

# fmt: off
for returns, name, args in (
    ## PyIter_*
    # (Int, "PyIter_Check", {"o": PyObject}),
    (Int, "PyIter_NextItem", {"iter": PyObject, "item": PyObjectPtr}),
    (PyObject, "PyIter_Next", {"o": PyObject}),
    (PySendResult, "PyIter_Send", {"iter": PyObject, "arg": PyObject, "presult": PyObjectPtr}),
    # (Int, "PySequence_Check", {"o": PyObject}),
    # (Py_ssize_t, "PySequence_Size", {"o": PyObject}),
    # (Py_ssize_t, "PySequence_Length", {"o": PyObject}),
    (PyObject, "PySequence_Concat", {"o1": PyObject, "o2": PyObject}),
    (PyObject, "PySequence_Repeat", {"o": PyObject, "count": Py_ssize_t}),
    # (PyObject, "PySequence_GetItem", {"o": PyObject, "i": Py_ssize_t}),
    (PyObject, "PySequence_GetSlice", {"o": PyObject, "i1": Py_ssize_t, "i2": Py_ssize_t}),
    # (Int, "PySequence_SetItem", {"o": PyObject, "i": Py_ssize_t, "v": PyObject}),
    # (Int, "PySequence_DelItem", {"o": PyObject, "i": Py_ssize_t}),
    (Int, "PySequence_SetSlice", {"o": PyObject, "i1": Py_ssize_t, "i": Py_ssize_t}),
    (Int, "PySequence_DelSlice", {"o": PyObject, "i1": Py_ssize_t, "i2": Py_ssize_t}),
    (PyObject, "PySequence_Tuple", {"o": PyObject}),
    (PyObject, "PySequence_List", {"o": PyObject}),
    # (PyObject, "PySequence_Fast", {"o": PyObject, const char* m}),
    (Py_ssize_t, "PySequence_Count", {"o": PyObject, "value": PyObject}),
    (Int, "PySequence_Contains", {"seq": PyObject, "ob": PyObject}),
    (Int, "PySequence_In", {"o": PyObject, "value": PyObject}),
    # (Py_ssize_t, "PySequence_Index", {"o": PyObject, "value": PyObject}),
    (PyObject, "PySequence_InPlaceConcat", {"o1": PyObject, "o2": PyObject}),
    ## PyNumber_*
    # (Int, "PyNumber_Check", {"o": PyObject}),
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
    # (PyObject , "PyNumber_Index", {"o": PyObject}),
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

from mlir import ir


class ForOp(Python.Operation, name="for"):
    """Iterate over a Python iterable.

    Conceptual form:

      "py.for"(%iterable) ({
      ^bb0(%item: !py.object):
        ...
        "py.yield"() : () -> ()
      }) : (!py.object) -> ()
    """

    iterable: Operand[PyObject]
    carried: Sequence[Operand[PyObject]]
    final_values: Sequence[Result[PyObject]]
    body: Region


class YieldControlOp(Python.Operation, name="cf_yield", traits=[ir.IsTerminatorTrait]):
    """`yield` is it's own keyword in python, so we mangle the MLIR `yield`."""

    args: Sequence[Operand[PyObject]]


class IsNULLOp(Python.Operation, name="is_null"):
    value: Operand[PyObject]
    result: Result[ir.IntegerType[1]]


class IsNotNULLOp(Python.Operation, name="is_not_null"):
    value: Operand[PyObject]
    result: Result[ir.IntegerType[1]]
