import ast
import ctypes
from functools import wraps
import inspect

from mlir import ir
from mlir.execution_engine import ExecutionEngine
from mlir.passmanager import PassManager

from .visitor import MLIRVisitor

PASSES = (
    "canonicalize",
    "cse",
    "convert-scf-to-cf",
    "convert-cf-to-llvm,"
    "convert-func-to-llvm",
    "convert-arith-to-llvm",
    "reconcile-unrealized-casts",
)


def to_ast(func):
    """Get the AST for a function."""
    return func if isinstance(func, ast.AST) else \
        ast.parse(inspect.getsource(func.__code__))


def print_ast(func):
    print(ast.dump(to_ast(func), indent=4))
    return func


def to_mlir(
        func=None,
        passes: tuple = PASSES,
        verify=True,
        context: ir.Context | None = None,
):

    def wrapper(fun):
        with (context or ir.Context()) as ctx, ir.Location.unknown():
            visitor = MLIRVisitor(ctx)
            module = ir.Module.create()
            with ir.InsertionPoint(module.body):
                visitor.visit(to_ast(fun))

            if verify:
                try:
                    module.operation.verify()
                except ir.MLIRError:
                    module.dump()
                    raise

            if passes:
                pm = PassManager.parse(f"builtin.module({','.join(passes)})")
                pm.enable_verifier(True)
                pm.run(module.operation)

        return module

    return wrapper if func is None else wrapper(func)


def print_mlir(
        func=None,
        passes: tuple = PASSES,
        verify=True,
        context: ir.Context | None = None,
):

    def wrapper(fun):
        to_mlir(fun, passes=passes, verify=verify, context=context).dump()
        return fun
    
    return wrapper if func is None else wrapper(func)



def jit(
        func,
        passes: tuple = PASSES,
        verify=True,
        context: ir.Context | None = None,
):
    ## Make AST
    tree, = ast.parse(inspect.getsource(func.__code__)).body
    module = to_mlir(tree, passes=passes, verify=verify, context=context)

    ## JIT Engine
    engine = ExecutionEngine(module)
    if not (ptr := engine.raw_lookup(func.__name__)):
        raise RuntimeError(f"Could not find @{func.__name__}")
    prototype = ctypes.CFUNCTYPE(None, ctypes.POINTER(ctypes.c_void_p))
    cfunc = prototype(ptr)


    ## Python wrapper

    nargs = len(tree.args.posonlyargs) + len(tree.args.args)
    print(nargs)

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