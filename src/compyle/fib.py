
def fib(n: int = 1) -> int:
    a = 0
    b = 1
    for _ in range(1, n):
        c = a
        a = b
        b = b + c
    return b
