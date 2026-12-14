from mlir import ir
from mlir.dialects.ext import Dialect, Operand, Result


class Python(Dialect, name="py"): ...


class PyObject(Python.Type, name="object"): ...


class ConstantOp(Python.Operation, name="constant"):
    value: ir.StringAttr
    result: Result[PyObject]


class new_op(Python.Operation, name="__new__"):
    """object.__new__(cls[, ...])"""

    value: Operand[PyObject]
    result: Result[PyObject]


class init_op(Python.Operation, name="__init__"):
    """object.__init__(self[, ...])"""

    value: Operand[PyObject]
    result: Result[PyObject]


class del_op(Python.Operation, name="__del__"):
    """object.__del__(self)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class repr_op(Python.Operation, name="__repr__"):
    """object.__repr__(self)¶"""

    value: Operand[PyObject]
    result: Result[PyObject]


class str_op(Python.Operation, name="__str__"):
    """object.__str__(self)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class bytes_op(Python.Operation, name="__bytes__"):
    """object.__bytes__(self)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class format_op(Python.Operation, name="__format__"):
    """object.__format__(self, format_spec)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class lt_op(Python.Operation, name="__lt__"):
    """object.__lt__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class le_op(Python.Operation, name="__le__"):
    """object.__le__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class eq_op(Python.Operation, name="__eq__"):
    """object.__eq__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class ne_op(Python.Operation, name="__ne__"):
    """object.__ne__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class gt_op(Python.Operation, name="__gt__"):
    """object.__gt__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class ge_op(Python.Operation, name="__ge__"):
    """object.__ge__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class hash_op(Python.Operation, name="__hash__"):
    """object.__hash__(self)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class bool_op(Python.Operation, name="__bool__"):
    """object.__bool__(self)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class getattr_op(Python.Operation, name="__getattr__"):
    """object.__getattr__(self, name)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class getattribute_op(Python.Operation, name="__getattribute__"):
    """object.__getattribute__(self, name)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class setattr_op(Python.Operation, name="__setattr__"):
    """object.__setattr__(self, name, value)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class delattr_op(Python.Operation, name="__delattr__"):
    """object.__delattr__(self, name)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class dir_op(Python.Operation, name="__dir__"):
    """object.__dir__(self)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class get_op(Python.Operation, name="__get__"):
    """object.__get__(self, instance, owner=None)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class set_op(Python.Operation, name="__set__"):
    """object.__set__(self, instance, value)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class delete_op(Python.Operation, name="__delete__"):
    """object.__delete__(self, instance)¶"""

    value: Operand[PyObject]
    result: Result[PyObject]


class init_subclass_op(Python.Operation, name="__init_subclass__"):
    """classmethod __init_subclass__object.(cls)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class set_name_op(Python.Operation, name="__set_name__"):
    """object.__set_name__(self, owner, name)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class len_op(Python.Operation, name="__len__"):
    """object.__len__(self)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class length_hint_op(Python.Operation, name="__length_hint__"):
    """object.__length_hint__(self)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class getitem_op(Python.Operation, name="__getitem__"):
    """object.__getitem__(self, subscript)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class setitem_op(Python.Operation, name="__setitem__"):
    """object.__setitem__(self, key, value)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class delitem_op(Python.Operation, name="__delitem__"):
    """object.__delitem__(self, key)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class missing_op(Python.Operation, name="__missing__"):
    """object.__missing__(self, key)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class iter_op(Python.Operation, name="__iter__"):
    """object.__iter__(self)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class reversed_op(Python.Operation, name="__reversed__"):
    """object.__reversed__(self)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class contains_op(Python.Operation, name="__contains__"):
    """object.__contains__(self, item)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class add_op(Python.Operation, name="__add__"):
    """object.__add__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class sub_op(Python.Operation, name="__sub__"):
    """object.__sub__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class mul_op(Python.Operation, name="__mul__"):
    """object.__mul__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class matmul_op(Python.Operation, name="__matmul__"):
    """object.__matmul__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class truediv_op(Python.Operation, name="__truediv__"):
    """object.__truediv__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class floordiv_op(Python.Operation, name="__floordiv__"):
    """object.__floordiv__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class mod_op(Python.Operation, name="__mod__"):
    """object.__mod__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class divmod_op(Python.Operation, name="__divmod__"):
    """object.__divmod__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class pow_op(Python.Operation, name="__pow__"):
    """object.__pow__(self, other[, modulo])"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class lshift_op(Python.Operation, name="__lshift__"):
    """object.__lshift__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class rshift_op(Python.Operation, name="__rshift__"):
    """object.__rshift__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class and_op(Python.Operation, name="__and__"):
    """object.__and__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class xor_op(Python.Operation, name="__xor__"):
    """object.__xor__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class or_op(Python.Operation, name="__or__"):
    """object.__or__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class radd_op(Python.Operation, name="__radd__"):
    """object.__radd__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class rsub_op(Python.Operation, name="__rsub__"):
    """object.__rsub__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class rmul_op(Python.Operation, name="__rmul__"):
    """object.__rmul__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class rmatmul_op(Python.Operation, name="__rmatmul__"):
    """object.__rmatmul__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class rtruediv_op(Python.Operation, name="__rtruediv__"):
    """object.__rtruediv__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class rfloordiv_op(Python.Operation, name="__rfloordiv__"):
    """object.__rfloordiv__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class rmod_op(Python.Operation, name="__rmod__"):
    """object.__rmod__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class rdivmod_op(Python.Operation, name="__rdivmod__"):
    """object.__rdivmod__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class rpow_op(Python.Operation, name="__rpow__"):
    """object.__rpow__(self, other[, modulo])"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class rlshift_op(Python.Operation, name="__rlshift__"):
    """object.__rlshift__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class rrshift_op(Python.Operation, name="__rrshift__"):
    """object.__rrshift__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class rand_op(Python.Operation, name="__rand__"):
    """object.__rand__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class rxor_op(Python.Operation, name="__rxor__"):
    """object.__rxor__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class ror_op(Python.Operation, name="__ror__"):
    """object.__ror__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class iadd_op(Python.Operation, name="__iadd__"):
    """object.__iadd__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class isub_op(Python.Operation, name="__isub__"):
    """object.__isub__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class imul_op(Python.Operation, name="__imul__"):
    """object.__imul__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class imatmul_op(Python.Operation, name="__imatmul__"):
    """object.__imatmul__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class itruediv_op(Python.Operation, name="__itruediv__"):
    """object.__itruediv__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class ifloordiv_op(Python.Operation, name="__ifloordiv__"):
    """object.__ifloordiv__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class imod_op(Python.Operation, name="__imod__"):
    """object.__imod__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class ipow_op(Python.Operation, name="__ipow__"):
    """object.__ipow__(self, other[, modulo])"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class ilshift_op(Python.Operation, name="__ilshift__"):
    """object.__ilshift__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class irshift_op(Python.Operation, name="__irshift__"):
    """object.__irshift__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class iand_op(Python.Operation, name="__iand__"):
    """object.__iand__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class ixor_op(Python.Operation, name="__ixor__"):
    """object.__ixor__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class ior_op(Python.Operation, name="__ior__"):
    """object.__ior__(self, other)"""

    lhs: Operand[PyObject]
    rhs: Operand[PyObject]
    result: Result[PyObject]


class neg_op(Python.Operation, name="__neg__"):
    """object.__neg__(self)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class pos_op(Python.Operation, name="__pos__"):
    """object.__pos__(self)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class abs_op(Python.Operation, name="__abs__"):
    """object.__abs__(self)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class invert_op(Python.Operation, name="__invert__"):
    """object.__invert__(self)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class complex_op(Python.Operation, name="__complex__"):
    """object.__complex__(self)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class int_op(Python.Operation, name="__int__"):
    """object.__int__(self)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class float_op(Python.Operation, name="__float__"):
    """object.__float__(self)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class index_op(Python.Operation, name="__index__"):
    """object.__index__(self)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class round_op(Python.Operation, name="__round__"):
    """object.__round__(self[, ndigits])"""

    value: Operand[PyObject]
    result: Result[PyObject]


class trunc_op(Python.Operation, name="__trunc__"):
    """object.__trunc__(self)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class floor_op(Python.Operation, name="__floor__"):
    """object.__floor__(self)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class ceil_op(Python.Operation, name="__ceil__"):
    """object.__ceil__(self)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class enter_op(Python.Operation, name="__enter__"):
    """object.__enter__(self)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class exit_op(Python.Operation, name="__exit__"):
    """object.__exit__(self, exc_type, exc_value, traceback)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class match_args_op(Python.Operation, name="__match_args__"):
    """object.__match_args__"""

    value: Operand[PyObject]
    result: Result[PyObject]


class buffer_op(Python.Operation, name="__buffer__"):
    """object.__buffer__(self, flags)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class release_buffer_op(Python.Operation, name="__release_buffer__"):
    """object.__release_buffer__(self, buffer)"""

    value: Operand[PyObject]
    result: Result[PyObject]


class annotate_op(Python.Operation, name="__annotate__"):
    """object.__annotate__(format)"""

    value: Operand[PyObject]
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
