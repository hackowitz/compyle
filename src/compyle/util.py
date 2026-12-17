from mlir import ir
from mlir.dialects import func, builtin, llvm

from . import dialect as py


def get_root_namespace():
    op = ir.InsertionPoint.current.block.owner
    while op.parent:
        op = op.parent
    return op.regions[0].blocks[0]


def get_enclosing_namespace():
    op = ir.InsertionPoint.current.block.owner
    while op:
        if isinstance(op, func.FuncOp) or op.name in {"func.func", "builtin.module"}:
            return op.regions[0].blocks[0]
        op = op.parent
    raise ValueError(f"unowned op: {ir.InsertionPoint.current.block.owner.name}")


def concrete_type(constraint, pyobject=py.PyObject):
    """Gte a real type, given a type hint."""
    if constraint is py.PyObject:
        return pyobject.get()
    if constraint == ir.IntegerType[32]:
        return ir.IntegerType.get_signless(32)
    if constraint == ir.IntegerType[64]:
        return ir.IntegerType.get_signless(64)
    raise ValueError(constraint)


def concrete_inputs(op: py.Python.Operation, pyobject=py.PyObject) -> list:
    inputs = [
        # concrete_type(operand.constraint)
        concrete_type(arg, pyobject)
        # for operand in op.__annotations__.values()
        for operand in op.cpython_args
        # if isinstance(operand, ext.OperandDef)
        for arg in op.__annotations__[operand].__args__
    ]
    # if isinstance(op, type) else [
    #     pyobject if operand.type is py.PyObject else operand.type
    #     for operand in op.operands
    # # ]
    # print("debug", op.__annotations__, flush=True)
    # print("debug", inputs, flush=True)
    return inputs


def concrete_results(op: py.Python.Operation, pyobject=py.PyObject) -> list:
    return [concrete_type(arg, pyobject) for arg in op.__annotations__["result"].__args__]


def declare_capi_function(op):
    if not (name := getattr(op, "cpython_name", None)):
        return True  # error
    module = ir.get_parent_of_type(ir.InsertionPoint.current.block.owner.opview, builtin.ModuleOp)
    if name in ir.SymbolTable(module):
        return False
    with ir.InsertionPoint(module.regions[0].blocks[0]):
        signature = ir.FunctionType.get(
            inputs=concrete_inputs(op, pyobject=llvm.PointerType),
            results=concrete_results(op, pyobject=llvm.PointerType),
        )
        stub = func.FuncOp(name, signature)
        stub.attributes["sym_visibility"] = ir.StringAttr.get("private")
        stub.attributes["llvm.emit_c_interface"] = ir.UnitAttr.get()
        return False


    