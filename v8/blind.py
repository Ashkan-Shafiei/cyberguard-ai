"""The operator can read a destination only after k distinct people have reported it (the idea of STAR, CCS 2022).

A reference implementation with the standard library. It shows that the gate can work without a list of everybody's
destinations. It is not audited. `randomness` stands for an oblivious function run by a second party that sees no reports;
one report per person and key must be enforced by sign-in tokens.
"""

import hashlib
import hmac
import secrets

P = 2**521 - 1


def randomness(secret, key):
    return hmac.new(secret, key.encode(), hashlib.sha512).digest()


def derive(r, label):
    return int.from_bytes(hashlib.shake_256(r + label.encode()).digest(80), "big") % P


def seal(number, data):
    k = number.to_bytes(66, "big")
    body = bytes(a ^ b for a, b in zip(data, hashlib.shake_256(b"stream" + k).digest(len(data))))
    return body, hmac.new(k, body, hashlib.sha256).digest()


def report(r, key, k):
    """What one person's agent sends: a tag for grouping, one share, and the sealed key. Below k shares it reveals nothing."""
    line = [derive(r, f"coefficient {i}") for i in range(k)]  # everybody who holds this key draws the same curve
    x = secrets.randbelow(P - 1) + 1
    return derive(r, "tag"), (x, sum(c * pow(x, i, P) for i, c in enumerate(line)) % P), seal(line[0], key.encode())


def reveal(shares, sealed):
    """The key, or None if the shares are too few."""
    number = 0
    for i, (x, y) in enumerate(shares):
        top = bottom = 1
        for j, (z, _) in enumerate(shares):
            if i != j:
                top, bottom = top * -z % P, bottom * (x - z) % P
        number = (number + y * top * pow(bottom, -1, P)) % P
    body, mark = sealed
    k = number.to_bytes(66, "big")
    if not hmac.compare_digest(mark, hmac.new(k, body, hashlib.sha256).digest()):
        return None
    return bytes(a ^ b for a, b in zip(body, hashlib.shake_256(b"stream" + k).digest(len(body)))).decode()
