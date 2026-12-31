"""A textbook RSA key with tiny primes: the modular inverse at work.

For learning only. Real programs use a maintained library, keys of at least
2048 bits and padding.  Run:  python3 rsa_example.py
"""
from euclid import mod_inverse


def main() -> None:
    p, q = 61, 53
    n = p * q
    phi = (p - 1) * (q - 1)
    e = 17
    d = mod_inverse(e, phi)
    if d is None:
        raise SystemExit("e and phi share a factor: choose another e")
    print(f"n = {n}, phi = {phi}, e = {e}, d = {d}")

    message = 65
    secret = pow(message, e, n)
    print(f"{message} encrypted is {secret}")
    print(f"{secret} decrypted is {pow(secret, d, n)}")


if __name__ == "__main__":
    main()
