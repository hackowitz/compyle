import ctypes
from mlir.ir import Context, Module
from mlir.execution_engine import ExecutionEngine


with Context() as ctx:
    module = Module.parseFile("fib.mlir")
print("1. Creating engine...", flush=True)
engine = ExecutionEngine(module)
print("2. Looking up symbol...", flush=True)
if not (ptr := engine.raw_lookup("fib")):
    raise RuntimeError("Could not find packed wrapper for fib")
print("3. Preparing cfunc...", flush=True)
prototype = ctypes.CFUNCTYPE(None, ctypes.POINTER(ctypes.c_void_p))
cfunc = prototype(ptr)
print("4. Preparing parameters...", flush=True)
n = ctypes.c_int64(8)
result = ctypes.c_int64()
args = (ctypes.c_void_p * 2)(
    ctypes.cast(ctypes.pointer(n), ctypes.c_void_p),
    ctypes.cast(ctypes.pointer(result), ctypes.c_void_p),
)
print("5. Calling cfunc(8)...", flush=True)
cfunc(args)
print("Result:", result.value, flush=True)
