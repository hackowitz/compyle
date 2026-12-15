# compyle
JIT compile `python` with LLVM/MLIR

View the presentation on [SlideKraft](https://slidekraft.com/slides/share/open?url=https%3A%2F%2Fraw.githubusercontent.com%2Fhackowitz%2Fcompyle%2Frefs%2Fheads%2Fmain%2Fpresentation.slides)


## Installation

`compyle` uses the `uv` build system. Run `uv sync` from the project root to create a virtual environment and install the project in editable mode along with it's dependencies.

The project also LLVM and MLIR with MLIR python bindings to be installed. It is outside the scope of this project to distribute these bindings as a python library, so you have to build from source. Follow the getting started docs for [MLIR](https://mlir.llvm.org/getting_started/), [LLVM](https://llvm.org/docs/GettingStarted.html) instructions, and [MLIR Python Bindings](https://mlir.llvm.org/docs/Bindings/Python/). The exact usage maybe different depending on your system, but we be something like:
```sh
$ git clone --depth 1 https://github.com/llvm/llvm-project.git
$ mkdir llvm-project/build & cd llvm-project/build
$ cmake -G Ninja ../llvm \           
   -DMLIR_ENABLE_BINDINGS_PYTHON=ON \
   -DPython3_EXECUTABLE=$(which python) \
   -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DLLVM_ENABLE_LLD=ON \
   -DLLVM_ENABLE_PROJECTS="mlir" \
   -DLLVM_BUILD_EXAMPLES=ON \
   -DLLVM_TARGETS_TO_BUILD="Native;NVPTX;AMDGPU" \
   -DCMAKE_BUILD_TYPE=Release \
   -DLLVM_ENABLE_ASSERTIONS=ON \
   -DLLVM_CCACHE_BUILD=ON
$ cmake --build . --target check-mlir
```
The `mlir` python package will be in `./tools/mlir/python_packages/mlir_core/`. Add this into your virtual environment however you like. I like using a `*.pth` file to add the directory to the `PYTHONPATH` environment-wide:
```
$ realpath tools/mlir/python_packages/mlir_core > $VIRTUAL_ENV/lib/python3.14/site-packages/mlir.pth  
```
There may be an easier way to do this, so please let me know.


## Usage

Just annotate your fucntions with type hints and decorate them with `compyle.jit`.
```python
import compyle

@compyle.jit
def fib(n: int) -> int:
    a, b = 0, 1
    for _ in range(1, n):
        a, b = (b, a + b)
    return b

fib(92)
# 7540113804746346429
```
