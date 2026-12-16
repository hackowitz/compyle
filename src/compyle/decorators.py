import ast
import ctypes
from functools import wraps
import inspect
import sys

from mlir import ir
from mlir.execution_engine import ExecutionEngine
from mlir.passmanager import PassManager

from . import rewrite
from .visitor import MLIRVisitor

PASSES = (
    "canonicalize",
    "cse",
    "convert-scf-to-cf",
    "convert-cf-to-llvm",
    ("convert-py-constant-to-arith", rewrite.convert_py_constant_to_arith),
    # ("convert-py-literals-to-arith", rewrite.convert_py_literals_to_arith),
    ("convert-py-magics-to-func", rewrite.convert_py_magics_to_func),
    # ("convert-py-object-to-llvm", rewrite.convert_py_object_to_llvm),
    "convert-func-to-llvm",
    "convert-arith-to-llvm",
    "reconcile-unrealized-casts",
)

def to_ast(func):
    """Get the AST for a function."""
    (func._ast,) = ast.parse(inspect.getsource(func.__code__)).body
    return func._ast


def print_ast(func):
    print(ast.dump(to_ast(func), indent=4))
    return func


def jit(
    func,
    passes: tuple = PASSES,
    verify=True,
    context: ir.Context | None = None,
):
    ## Make AST
    with context or ir.Context() as ctx, ir.Location.unknown():
        module = ir.Module.create()
        visitor = MLIRVisitor(ctx, func)
        with ir.InsertionPoint(module.body):
            visitor.declare_capi_functions()
            visitor.visit(to_ast(func))

        if verify:
            try:
                module.operation.verify()
            except ir.MLIRError:
                module.dump()
                sys.stderr.flush()
                raise

        if passes:
            # pm = PassManager.parse(f"builtin.module({','.join(passes)})")
            pm = PassManager("any")
            for pass_ in passes:
                if isinstance(pass_, tuple):
                    pm.add(pass_[1], name=pass_[0])
                else:
                    pm.add(pass_)
            pm.enable_verifier(True)
            pm.run(module.operation)

    module.dump()
    ## JIT Engine
    engine = ExecutionEngine(module)
    for name, callee in visitor.callees.items():
        engine.register_runtime(name, callee)
    if not (ptr := engine.raw_lookup(func.__name__)):
        raise RuntimeError(f"Could not find @{func.__name__}")
    prototype = ctypes.CFUNCTYPE(None, ctypes.POINTER(ctypes.c_void_p))
    cfunc = prototype(ptr)

    ## Python wrapper

    nargs = len(func._ast.args.posonlyargs) + len(func._ast.args.args)

    @wraps(func)
    def wrapper(*values):
        nonlocal engine, cfunc, nargs

        inputs = [ctypes.c_int64(value) for value in values]
        result = ctypes.c_int64()

        # Each entry points to storage for an argument or the result.
        args = (ctypes.c_void_p * (nargs + 1))(
            *(
                ctypes.cast(ctypes.pointer(value), ctypes.c_void_p)
                for value in inputs
            ),
            ctypes.cast(ctypes.pointer(result), ctypes.c_void_p),
        )
        cfunc(args)
        return result.value

    return wrapper
