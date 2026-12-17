import pytest

import compyle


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


@pytest.mark.parametrize('obj', [1, 2.3, "a", UserClass(1, "a")])
def test_mul_constant(obj):

    @compyle.jit
    def double(x):
        return x * 2

    assert double(obj) == obj * 2


@pytest.mark.parametrize('obj', [1, 2.3, "a", UserClass(1, "a")])
def test_rmul_constant(obj):

    @compyle.jit
    def double(x):
        return 2 * x

    assert double(obj) == 2 * obj
