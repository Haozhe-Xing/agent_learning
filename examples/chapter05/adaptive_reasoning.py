"""Spend more work on a larger multiplication. Check each candidate independently."""


def select(paths, a, b):
    for name, value in paths:
        if divmod(value, a) == (b, 0):
            return name, value
    raise ValueError("No verified answer")


def solve(a, b):
    if a <= 0 or b <= 0:
        raise ValueError("Use positive integers")
    if max(a, b) < 10:
        return "direct", a * b
    tens, ones = divmod(b, 10)
    paths = [("rounded estimate", a * tens * 10),
             ("split", a * tens * 10 + a * ones), ("direct", a * b)]
    return select(paths, a, b)


if __name__ == "__main__":
    print(solve(2, 3), solve(12, 18))
