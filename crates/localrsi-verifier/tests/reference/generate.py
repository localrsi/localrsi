#!/usr/bin/env python3
"""Reference values for `st_vectors` (05, section 14), in arbitrary precision.

    python3 crates/localrsi-verifier/tests/reference/generate.py > \
        crates/localrsi-verifier/tests/reference/statistics.tsv

Standard library only. Statistics are exact fractions and tails are summed with 60 digits, so
the file does not inherit the rounding of any statistics package. The vectors that section 2 of the
specification took from SciPy are tested separately.
"""

import random
from decimal import Decimal, getcontext
from fractions import Fraction
from math import comb

getcontext().prec = 60
PI = Decimal("3.14159265358979323846264338327950288419716939937510582097494459")
BERNOULLI = [
    Fraction(1, 6), Fraction(-1, 30), Fraction(1, 42), Fraction(-1, 30), Fraction(5, 66),
    Fraction(-691, 2730), Fraction(7, 6), Fraction(-3617, 510), Fraction(43867, 798),
    Fraction(-174611, 330), Fraction(854513, 138), Fraction(-236364091, 2730),
]  # fmt: skip


def dec(value):
    if isinstance(value, Fraction):
        return Decimal(value.numerator) / Decimal(value.denominator)
    return Decimal(value)


def ln_gamma(x):
    """Stirling's series after a shift to x > 60."""
    x, shift = dec(x), Decimal(0)
    while x < 60:
        shift += x.ln()
        x += 1
    total = (x - Decimal("0.5")) * x.ln() - x + (2 * PI).ln() / 2
    for i, b in enumerate(BERNOULLI, 1):
        total += dec(b) / (2 * i * (2 * i - 1) * x ** (2 * i - 1))
    return total - shift


def ln_t_two_sided(t2, df):
    """ln P(|T| > t) = ln I_x(df/2, 1/2), x = df / (df + t²), as a series of positive terms."""
    t2, df = dec(t2), dec(df)
    if t2 == 0:
        return Decimal(0)
    x, a, b = df / (df + t2), df / 2, Decimal("0.5")
    if t2 < 1:
        # The other side converges faster.
        y = t2 / (df + t2)
        return (1 - ln_beta_series(y, b, a).exp()).ln()
    return ln_beta_series(x, a, b)


def ln_beta_series(x, a, b):
    term = total = Decimal(1)
    n = 0
    while term > total * Decimal("1e-50"):
        term *= (a + b + n) / (a + 1 + n) * x
        total += term
        n += 1
    ln_beta = ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b)
    return a * x.ln() + b * (1 - x).ln() - a.ln() - ln_beta + total.ln()


def ln_chi2(x2, df):
    """ln Q(df/2, x2/2). The complement of the series, with enough digits for its cancellation."""
    getcontext().prec = 60 + int(float(x2) / 2 / 2.3) + 5
    x, a = dec(x2) / 2, Decimal(df) / 2
    if x == 0:
        return Decimal(0)
    term = total = 1 / a
    n = 0
    while term > total * Decimal(10) ** (-getcontext().prec):
        n += 1
        term *= x / (a + n)
        total += term
    if df % 2 == 0:
        # Exact finite sum.
        term = total = Decimal(1)
        for i in range(1, df // 2):
            term *= x / i
            total += term
        result = -x + total.ln()
    else:
        result = a * x.ln() - x - ln_gamma(a) + gamma_fraction(a, x).ln()
        if x < a + 1:
            lower = (a * x.ln() - x - ln_gamma(a)).exp() * dec_series(a, x)
            result = (1 - lower).ln()
    getcontext().prec = 60
    return +result


def dec_series(a, x):
    term = total = 1 / a
    n = 0
    while term > total * Decimal("1e-50"):
        n += 1
        term *= x / (a + n)
        total += term
    return total


def gamma_fraction(a, x):
    value = Decimal(0)
    for i in range(3000, 0, -1):
        value = Decimal(i) * (Decimal(i) - a) / (x + 2 * i + 1 - a - value)
    return 1 / (x + 1 - a - value)


def moments(values):
    n = len(values)
    mean = Fraction(sum(values), n)
    return n, mean, sum((v - mean) ** 2 for v in values) / (n - 1)


def show(value):
    return format(+dec(value), ".17e") if not isinstance(value, int) else str(value)


def row(test, data, *results):
    print("\t".join([test, " ".join(map(str, data)), *map(show, results)]))


def ln10(value):
    return value / Decimal(10).ln()


def fisher(rng):
    size = rng.choice([8, 40, 300])
    a, b, c, d = (rng.randint(0, size) for _ in range(4))
    n1, n2, k = a + b, c + d, a + c
    if 0 in (n1, n2, k, b + d):
        return fisher(rng)
    weight = {i: comb(n1, i) * comb(n2, k - i) for i in range(max(0, k - n2), min(k, n1) + 1)}
    tail = sum(w for w in weight.values() if w <= weight[a])
    p = Fraction(tail, comb(n1 + n2, k))
    row("fisher", [a, b, c, d], ln10(dec(p).ln()))


def welch(rng):
    shift = rng.choice([0, 1, 5, 40])
    x = [rng.randint(0, 50) for _ in range(rng.randint(2, 20))]
    y = [rng.randint(0, 80) + shift for _ in range(rng.randint(2, 20))]
    (n1, m1, v1), (n2, m2, v2) = moments(x), moments(y)
    if v1 == 0 or v2 == 0:
        return welch(rng)
    a, b = v1 / n1, v2 / n2
    t2 = (m1 - m2) ** 2 / (a + b)
    df = (a + b) ** 2 / (a**2 / (n1 - 1) + b**2 / (n2 - 1))
    t = dec(t2).sqrt() * (1 if m1 >= m2 else -1)
    row("welch", [*x, "|", *y], t, df, ln10(ln_t_two_sided(t2, df)))


def mann_whitney_exact(rng):
    n1, n2 = rng.randint(2, 7), rng.randint(2, 7)
    pool = rng.sample(range(100), n1 + n2)
    x, y = pool[:n1], pool[n1:]
    u = sum(a > b for a in x for b in y)
    counts = {(0, 0): 1}
    # Number of subsets of n1 ranks with a given sum.
    for rank in range(1, n1 + n2 + 1):
        for (size, total), ways in list(counts.items()):
            key = (size + 1, total + rank)
            counts[key] = counts.get(key, 0) + ways
    base = n1 * (n1 + 1) // 2
    top = max(u, n1 * n2 - u)
    tail = sum(w for (size, total), w in counts.items() if size == n1 and total - base >= top)
    p = min(Fraction(1), Fraction(2 * tail, comb(n1 + n2, n1)))
    row("mann_whitney", [*x, "|", *y], Fraction(u), ln10(dec(p).ln()))


def mann_whitney_ties(rng):
    shift = rng.choice([0, 1, 3, 8])
    x = [rng.randint(0, 9) for _ in range(rng.randint(8, 30))]
    y = [rng.randint(0, 9) + shift for _ in range(rng.randint(8, 30))]
    if len({*x, *y}) == len(x) + len(y):
        return mann_whitney_ties(rng)
    n1, n2 = len(x), len(y)
    n = n1 + n2
    u = sum(Fraction(1 if a > b else 0) + Fraction(a == b, 2) for a in x for b in y)
    ties = sum(t**3 - t for t in ((x + y).count(v) for v in {*x, *y}))
    variance = Fraction(n1 * n2, 12) * (n + 1 - Fraction(ties, n * (n - 1)))
    distance = max(u, n1 * n2 - u) - Fraction(n1 * n2, 2) - Fraction(1, 2)
    ln_p = ln_chi2(distance**2 / variance, 1) if distance > 0 else Decimal(0)
    row("mann_whitney", [*x, "|", *y], u, ln10(ln_p))


def chi_square(rng):
    rows, cols = rng.randint(2, 4), rng.randint(2, 5)
    top = rng.choice([60, 200])
    table = [[rng.randint(20, top) for _ in range(cols)] for _ in range(rows)]
    total = sum(map(sum, table))
    r = [sum(line) for line in table]
    c = [sum(line[j] for line in table) for j in range(cols)]
    x2 = sum(
        (table[i][j] - Fraction(r[i] * c[j], total)) ** 2 / Fraction(r[i] * c[j], total)
        for i in range(rows)
        for j in range(cols)
    )
    df = (rows - 1) * (cols - 1)
    row("chi_square", [rows, cols, *sum(table, [])], x2, ln10(ln_chi2(x2, df)))


def two_proportions(rng):
    n1, n2 = rng.randint(100, 900), rng.randint(100, 900)
    a, b = rng.randint(20, n1 - 20), rng.randint(20, n2 - 20)
    pooled = Fraction(a + b, n1 + n2)
    delta = Fraction(a, n1) - Fraction(b, n2)
    z2 = delta**2 / (pooled * (1 - pooled) * (Fraction(1, n1) + Fraction(1, n2)))
    z = dec(z2).sqrt() * (1 if delta >= 0 else -1)
    row("two_proportions", [n1, a, n2, b], z, ln10(ln_chi2(z2, 1)))


def correlation(x, y):
    n = len(x)
    mx, my = Fraction(sum(x), n), Fraction(sum(y), n)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx, syy = sum((a - mx) ** 2 for a in x), sum((b - my) ** 2 for b in y)
    if sxx == 0 or syy == 0 or sxy**2 == sxx * syy:
        return None
    r2 = sxy**2 / (sxx * syy)
    r = dec(r2).sqrt() * (1 if sxy >= 0 else -1)
    return r, ln10(ln_t_two_sided(r2 * (n - 2) / (1 - r2), n - 2))


def pairs(rng):
    n, noise = rng.randint(10, 24), rng.choice([2, 10, 60])
    x = [rng.randint(0, 30) for _ in range(n)]
    return x, [a + rng.randint(-noise, noise) for a in x]


def pearson(rng):
    x, y = pairs(rng)
    row("pearson", [*x, "|", *y], *correlation(x, y))


def midranks(v):
    return [sum(b < a for b in v) + Fraction(v.count(a) + 1, 2) for a in v]


def spearman(rng):
    x, y = pairs(rng)
    row("spearman", [*x, "|", *y], *correlation(midranks(x), midranks(y)))


def solve(matrix, right):
    n = len(matrix)
    m = [line[:] + [r] for line, r in zip(matrix, right)]
    for i in range(n):
        pivot = next((j for j in range(i, n) if m[j][i] != 0), None)
        if pivot is None:
            return None
        m[i], m[pivot] = m[pivot], m[i]
        m[i] = [v / m[i][i] for v in m[i]]
        for j in range(n):
            if j != i:
                m[j] = [a - m[j][i] * b for a, b in zip(m[j], m[i])]
    return [line[n] for line in m]


def ols(rng):
    n = rng.randint(8, 16)
    x1 = [rng.randint(0, 40) for _ in range(n)]
    x2 = [rng.randint(0, 40) + a // 2 for a in x1]
    y = [3 * a - 2 * b + rng.randint(-30, 30) for a, b in zip(x1, x2)]
    design = [[Fraction(1), Fraction(a), Fraction(b)] for a, b in zip(x1, x2)]
    gram = [[sum(d[i] * d[j] for d in design) for j in range(3)] for i in range(3)]
    unit = [[Fraction(i == j) for j in range(3)] for i in range(3)]
    if solve(gram, unit[0]) is None:
        return ols(rng)
    inverse = [solve(gram, u) for u in unit]
    beta = solve(gram, [sum(d[i] * v for d, v in zip(design, y)) for i in range(3)])
    hc3 = residual = Fraction(0)
    for d, v in zip(design, y):
        weight = [sum(inverse[i][j] * d[j] for j in range(3)) for i in range(3)]
        leverage = sum(a * b for a, b in zip(weight, d))
        error = v - sum(a * b for a, b in zip(beta, d))
        if leverage == 1:
            return ols(rng)
        hc3 += (weight[1] * error / (1 - leverage)) ** 2
        residual += error**2
    classical = residual / (n - 3) * inverse[1][1]
    mean = Fraction(sum(y), n)
    r2 = 1 - residual / sum((v - mean) ** 2 for v in y)
    p = ln10(ln_t_two_sided(beta[1] ** 2 / hc3, n - 3))
    row("ols", [*y, "|", *x1, "|", *x2], beta[1], dec(hc3).sqrt(), dec(classical).sqrt(), r2, p)


def main():
    rng = random.Random(20260701)
    for test, count in [
        (fisher, 200),
        (welch, 200),
        (mann_whitney_exact, 100),
        (mann_whitney_ties, 100),
        (chi_square, 200),
        (two_proportions, 200),
        (pearson, 200),
        (spearman, 200),
        (ols, 200),
    ]:
        for _ in range(count):
            test(rng)


main()
