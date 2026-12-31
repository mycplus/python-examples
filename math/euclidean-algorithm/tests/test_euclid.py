"""Run from the example directory:  python3 -m unittest discover -s tests"""
import io
import math
import pathlib
import unittest
from contextlib import redirect_stdout

# Run from the example directory, which puts euclid.py on sys.path.
import euclid
import rsa_example
from euclid import extended_gcd, gcd, gcd_all, lcm, mod_inverse

HERE = pathlib.Path(__file__).resolve().parent


class EuclidTest(unittest.TestCase):
    def test_against_math_module(self) -> None:
        for a in range(-300, 301):
            for b in range(-300, 301):
                self.assertEqual(gcd(a, b), math.gcd(a, b), (a, b))
                self.assertEqual(lcm(a, b), math.lcm(a, b), (a, b))

    def test_large_numbers(self) -> None:
        a, b = 1, 1
        while a < 10**100:
            a, b = a + b, a
        self.assertEqual(gcd(a, b), 1)
        self.assertEqual(gcd(a * 10**50, b * 10**50), 10**50)

    def test_lists(self) -> None:
        self.assertEqual(gcd_all([84, 126, 210]), 42)
        self.assertEqual(gcd_all([6, 10, 15]), 1)
        self.assertEqual(gcd_all([0, -12, 18, 0]), 6)
        self.assertEqual(gcd_all([]), 0)

    def test_extended_gcd(self) -> None:
        for a in range(301):
            for b in range(301):
                g, x, y = extended_gcd(a, b)
                self.assertEqual((g, a * x + b * y), (math.gcd(a, b),) * 2, (a, b))

    def test_mod_inverse_against_pow(self) -> None:
        for m in range(2, 201):
            for a in range(-200, 201):
                if math.gcd(a, m) == 1:
                    self.assertEqual(mod_inverse(a, m), pow(a, -1, m), (a, m))
                else:
                    self.assertIsNone(mod_inverse(a, m), (a, m))

    def test_printed_output(self) -> None:
        for module, name in [(euclid, "euclid.txt"), (rsa_example, "rsa_example.txt")]:
            buf = io.StringIO()
            with redirect_stdout(buf):
                module.main()
            expected = (HERE / "expected" / name).read_text()
            self.assertEqual(buf.getvalue(), expected.replace("\r", ""))


if __name__ == "__main__":
    unittest.main()
