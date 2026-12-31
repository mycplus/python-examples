"""Greatest common divisor with the Euclidean algorithm, least common multiple,
the extended algorithm and the modular inverse.

Run:  python3 euclid.py
"""
from collections.abc import Iterable


def gcd(a: int, b: int) -> int:
    """Never negative, and gcd(0, 0) is 0."""
    a, b = abs(a), abs(b)
    while b:
        a, b = b, a % b
    return a


def lcm(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return abs(a) // gcd(a, b) * abs(b)


def gcd_all(numbers: Iterable[int]) -> int:
    result = 0                          # gcd(0, n) is |n|
    for n in numbers:
        result = gcd(result, n)
    return result


def extended_gcd(a: int, b: int) -> tuple[int, int, int]:
    """Return (g, x, y) with a * x + b * y == g, for a >= 0 and b >= 0."""
    x, next_x = 1, 0
    y, next_y = 0, 1
    while b:
        q = a // b
        a, b = b, a - q * b
        x, next_x = next_x, x - q * next_x
        y, next_y = next_y, y - q * next_y
    return a, x, y


def mod_inverse(a: int, m: int) -> int | None:
    """The i in 1 .. m - 1 with a * i % m == 1, for m >= 2, or None."""
    g, x, _ = extended_gcd(a % m, m)
    return x % m if g == 1 else None


def print_steps(a: int, b: int) -> None:
    while b:
        print(f"{a} = {a // b} * {b} + {a % b}")
        a, b = b, a % b


def main() -> None:
    print_steps(1071, 462)
    for a, b in [(1071, 462), (48, -18), (0, 7), (0, 0)]:
        print(f"gcd({a}, {b}) = {gcd(a, b)}")
    print("gcd(84, 126, 210) =", gcd_all([84, 126, 210]))
    print("lcm(100000, 75000) =", lcm(100000, 75000))
    g = gcd(1071, 462)
    print(f"1071/462 = {1071 // g}/{462 // g}")
    g, x, y = extended_gcd(240, 46)
    print(f"extended_gcd(240, 46): 240 * {x} + 46 * {y} = {g}")
    print("mod_inverse(17, 3120) =", mod_inverse(17, 3120))
    if mod_inverse(6, 9) is None:
        print("mod_inverse(6, 9) = none")


if __name__ == "__main__":
    main()
