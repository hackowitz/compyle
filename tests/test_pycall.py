import pytest

import compyle

TWO = 2


class UserClass:

    def __init__(self, a, b):
        self.a = a
        self.b = b

    def __repr__(self):
        return f"{self.__class__.__name__}({self.a}, {self.b})"

    def __mul__(self, other):
        return UserClass(self.a * other, self.b * other)

    def __rmul__(self, other):
        return UserClass(other * self.b, other * self.a)

    def __eq__(self, other):
        return (self.a == other.a) and (self.b == other.b)


@pytest.mark.parametrize("obj", [1, 2.3, "a", UserClass(1, "a")])
def test_mul_constant(obj):

    @compyle.jit
    def double(x):
        return x * 2

    assert double(obj) == obj * 2


@pytest.mark.parametrize(
    ["obj", "other"],
    [
        (4, 3),
        (2.3, 1.2),
        (3, 4.5),
        ("a", 3),
        (UserClass(1, "a"), 4),
        (UserClass(2, 3), UserClass(5, 7)),
    ],
)
def test_mul_params(obj, other):

    @compyle.jit
    def prod(x, y):
        return x * y

    assert prod(obj, other) == obj * other


@pytest.mark.parametrize("obj", [1, 2.3, "a", UserClass(1, "a")])
def test_rmul_constant(obj):

    @compyle.jit
    def double(x):
        return 2 * x

    assert double(obj) == 2 * obj


@pytest.mark.parametrize("obj", [1, 2.3, "a", UserClass(1, "a")])
def test_compile_time_nonlocal_var(obj):

    n = 2

    @compyle.jit
    def double(x):
        return x * n

    assert double(obj) == obj * 2


@pytest.mark.parametrize("obj", [1, 2.3, "a", UserClass(1, "a")])
def test_runtime_nonlocal_var(obj):

    @compyle.jit
    def double(x):
        return x * n

    n = 2

    assert (
        double(obj) == obj * 2
    ), "(PyEval_GetLocals | PyEval_GetGlobals) & PyDict_GetItemString"


@pytest.mark.parametrize("obj", [1, 2.3, "a", UserClass(1, "a")])
def test_compile_time_global_var(obj):

    @compyle.jit
    def double(x):
        return x * TWO

    assert double(obj) == obj * TWO
