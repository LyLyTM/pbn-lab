"""Piecewise Bernstein activations, exact rational census.

Toy model defined by this lab, inspired only by the abstract of
arXiv:2612.36615 (Piecewise Bernstein Networks).  A PBN here is a scalar
function on [knots[0], knots[-1]]: on each segment a Bernstein polynomial
of degree d, joined continuously (C0) at the interior knots.  Unique
parameters are K*d + 1 for K segments (shared knot coefficients).

Everything exact uses fractions.Fraction: evaluation, derivatives,
polynomial conversion, L2 projection onto the C0 (or C0+C1) space for
piecewise-polynomial targets, and L2 errors.  Float helpers are used
only for transcendental targets (sigmoid), sup-norm grids, eigenvalues
and derivative minima, and are labelled as such where they matter.
"""

from fractions import Fraction
from math import comb, exp, sqrt

F = Fraction


# ---------------------------------------------------------------- polynomials
# Polynomials are lists of Fraction coefficients, low degree first, in x.

def poly_trim(p):
    p = list(p)
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p


def poly_eval(p, x):
    acc = F(0)
    for c in reversed(p):
        acc = acc * x + c
    return acc


def poly_add(a, b):
    n = max(len(a), len(b))
    return poly_trim([(a[i] if i < len(a) else F(0)) +
                      (b[i] if i < len(b) else F(0)) for i in range(n)])


def poly_scale(a, s):
    return poly_trim([c * s for c in a])


def poly_mul(a, b):
    out = [F(0)] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        for j, cb in enumerate(b):
            out[i + j] += ca * cb
    return poly_trim(out)


def poly_integral(a, lo, hi):
    """Exact integral of polynomial a over [lo, hi]."""
    total = F(0)
    for i, c in enumerate(a):
        total += c * (hi ** (i + 1) - lo ** (i + 1)) / (i + 1)
    return total


def poly_shift_scale(a, alpha, beta):
    """Return polynomial in t for a(alpha + beta*t)."""
    out = [F(0)]
    power = [F(1)]
    base = [alpha, beta]
    for c in a:
        out = poly_add(out, poly_scale(power, c))
        power = poly_mul(power, base)
    return out


# ------------------------------------------------------------------ Bernstein

def bernstein_basis(d, i, t):
    return F(comb(d, i)) * t ** i * (1 - t) ** (d - i)


def bernstein_to_poly(coeffs):
    """Bernstein coefficients on t in [0,1] -> monomial poly in t."""
    d = len(coeffs) - 1
    out = [F(0)]
    for i, c in enumerate(coeffs):
        # C(d,i) t^i (1-t)^(d-i)
        term = [F(0)] * i + [F(comb(d, i)) * F(comb(d - i, j)) * (-1) ** j
                              for j in range(d - i + 1)]
        out = poly_add(out, poly_scale(term, c))
    return out


def poly_to_bernstein(poly_t, d):
    """Exact Bernstein coefficients (degree d) of a polynomial in t of
    degree <= d.  Raises if the polynomial degree exceeds d."""
    p = poly_trim(poly_t)
    if len(p) - 1 > d:
        raise ValueError("polynomial degree exceeds Bernstein degree")
    coeffs = []
    for i in range(d + 1):
        total = F(0)
        for j in range(min(i, len(p) - 1) + 1):
            # t^j = sum_i C(i,j)/C(d,j) B_{i,d}(t)
            total += p[j] * F(comb(i, j), comb(d, j))
        coeffs.append(total)
    return coeffs


class PBN:
    """Piecewise Bernstein function, C0 at interior knots (exact)."""

    def __init__(self, knots, degree, coeffs):
        self.knots = tuple(F(k) for k in knots)
        self.degree = degree
        self.coeffs = [[F(c) for c in seg] for seg in coeffs]
        if len(self.coeffs) != len(self.knots) - 1:
            raise ValueError("need one coefficient row per segment")
        for seg in self.coeffs:
            if len(seg) != degree + 1:
                raise ValueError("each segment needs degree+1 coefficients")
        for s in range(len(self.coeffs) - 1):
            if self.coeffs[s][-1] != self.coeffs[s + 1][0]:
                raise ValueError("C0 continuity violated at a knot")

    @property
    def segments(self):
        return len(self.coeffs)

    @property
    def n_params(self):
        return self.segments * self.degree + 1

    def params(self):
        """Unique parameters, left to right (knot coefficients once)."""
        out = []
        for seg in self.coeffs:
            out.extend(seg[:-1])
        out.append(self.coeffs[-1][-1])
        return out

    @classmethod
    def from_params(cls, knots, degree, params):
        params = [F(p) for p in params]
        k = len(knots) - 1
        if len(params) != k * degree + 1:
            raise ValueError("wrong parameter count")
        coeffs = [params[s * degree:(s + 1) * degree + 1] for s in range(k)]
        return cls(knots, degree, coeffs)

    def segment_of(self, x):
        x = F(x)
        if x <= self.knots[0]:
            return 0
        if x >= self.knots[-1]:
            return self.segments - 1
        for s in range(self.segments):
            if self.knots[s] <= x < self.knots[s + 1]:
                return s
        return self.segments - 1

    def eval(self, x):
        """Exact value; outside the interval the end segment's polynomial
        is extended (that is the extrapolation behaviour studied)."""
        x = F(x)
        s = self.segment_of(x)
        lo, hi = self.knots[s], self.knots[s + 1]
        t = (x - lo) / (hi - lo)
        return sum(c * bernstein_basis(self.degree, i, t)
                   for i, c in enumerate(self.coeffs[s]))

    def eval_float(self, x):
        x = float(x)
        knots = [float(k) for k in self.knots]
        s = 0
        if x >= knots[-1]:
            s = self.segments - 1
        else:
            for i in range(self.segments):
                if knots[i] <= x < knots[i + 1]:
                    s = i
                    break
        lo, hi = knots[s], knots[s + 1]
        t = (x - lo) / (hi - lo)
        d = self.degree
        return sum(float(c) * comb(d, i) * t ** i * (1 - t) ** (d - i)
                   for i, c in enumerate(self.coeffs[s]))

    def derivative(self, x, side="right"):
        x = F(x)
        if side == "left" and x in self.knots[1:-1]:
            s = self.knots.index(x) - 1
        else:
            s = self.segment_of(x)
        lo, hi = self.knots[s], self.knots[s + 1]
        t = (x - lo) / (hi - lo)
        d = self.degree
        if d == 0:
            return F(0)
        diffs = [self.coeffs[s][i + 1] - self.coeffs[s][i] for i in range(d)]
        return F(d) / (hi - lo) * sum(
            diffs[i] * bernstein_basis(d - 1, i, t) for i in range(d))

    def derivative_jumps(self):
        """Right-minus-left derivative at each interior knot (exact)."""
        return [self.derivative(k, "right") - self.derivative(k, "left")
                for k in self.knots[1:-1]]

    def segment_poly(self, s):
        """Monomial polynomial in x for segment s (exact)."""
        lo, hi = self.knots[s], self.knots[s + 1]
        poly_t = bernstein_to_poly(self.coeffs[s])
        # t = (x - lo)/(hi - lo)
        return poly_shift_scale(poly_t, -lo / (hi - lo), F(1) / (hi - lo))

    def gradient(self, x):
        """Gradient w.r.t. the unique parameters at x (exact, sparse)."""
        x = F(x)
        s = self.segment_of(x)
        lo, hi = self.knots[s], self.knots[s + 1]
        t = (x - lo) / (hi - lo)
        grad = [F(0)] * self.n_params
        for i in range(self.degree + 1):
            grad[s * self.degree + i] = bernstein_basis(self.degree, i, t)
        return grad

    def with_params(self, params):
        return PBN.from_params(self.knots, self.degree, params)


def uniform_knots(lo, hi, k):
    lo, hi = F(lo), F(hi)
    return tuple(lo + (hi - lo) * F(i, k) for i in range(k + 1))


def greville_points(knots, degree):
    """Parameter locations: segment s, coefficient i sits at
    lo + (i/d)*(hi-lo); knot parameters appear once."""
    pts = []
    for s in range(len(knots) - 1):
        lo, hi = F(knots[s]), F(knots[s + 1])
        for i in range(degree):
            pts.append(lo + (hi - lo) * F(i, degree))
    pts.append(F(knots[-1]))
    return pts


def from_sampling(knots, degree, f):
    """Coefficients = f at Greville points (Bernstein operator per
    segment).  f must accept and return Fraction for exactness."""
    params = [F(f(x)) for x in greville_points(knots, degree)]
    return PBN.from_params(knots, degree, params)


def from_piecewise_poly(knots, degree, pieces):
    """Exact coefficients when the target is piecewise polynomial with
    breaks only at knots and piece degree <= degree.  pieces: list of
    monomial polys in x, one per segment."""
    coeffs = []
    for s, piece in enumerate(pieces):
        lo, hi = F(knots[s]), F(knots[s + 1])
        poly_t = poly_shift_scale(piece, lo, hi - lo)
        coeffs.append(poly_to_bernstein(poly_t, degree))
    return PBN(knots, degree, coeffs)


# --------------------------------------------------------------------- targets
# A piecewise-polynomial target is a list of (lo, hi, poly in x) covering
# the interval; breaks need not coincide with PBN knots.

def target_relu(lo=F(-1), hi=F(1)):
    return [(lo, F(0), [F(0)]), (F(0), hi, [F(0), F(1)])]


def target_leaky(alpha=F(1, 10), lo=F(-1), hi=F(1)):
    return [(lo, F(0), [F(0), alpha]), (F(0), hi, [F(0), F(1)])]


def target_abs_shift(c, lo=F(-1), hi=F(1)):
    return [(lo, c, [c, F(-1)]), (c, hi, [-c, F(1)])]


def target_sq_relu(lo=F(-1), hi=F(1)):
    return [(lo, F(0), [F(0)]), (F(0), hi, [F(0), F(0), F(1)])]


def target_poly(poly, lo=F(-1), hi=F(1)):
    return [(lo, hi, [F(c) for c in poly])]


def target_eval(pieces, x):
    x = F(x)
    for lo, hi, poly in pieces:
        if lo <= x <= hi:
            return poly_eval(poly, x)
    raise ValueError("x outside target pieces")


def l2_error_sq(pbn, pieces):
    """Exact squared L2 error against a piecewise-polynomial target."""
    breaks = sorted(set([pbn.knots[0], pbn.knots[-1]] +
                        [b for lo, hi, _ in pieces for b in (lo, hi)] +
                        list(pbn.knots)))
    total = F(0)
    for a, b in zip(breaks, breaks[1:]):
        if a == b:
            continue
        mid = (a + b) / 2
        s = pbn.segment_of(mid)
        seg = pbn.segment_poly(s)
        tgt = None
        for lo, hi, poly in pieces:
            if lo <= mid <= hi:
                tgt = poly
                break
        diff = poly_add(seg, poly_scale(tgt, F(-1)))
        total += poly_integral(poly_mul(diff, diff), a, b)
    return total


def l2_error(pbn, pieces):
    return sqrt(float(l2_error_sq(pbn, pieces)))


# --------------------------------------------------------------- linear algebra

def solve_exact(matrix, rhs):
    """Gaussian elimination over Fraction."""
    n = len(rhs)
    aug = [list(matrix[i]) + [rhs[i]] for i in range(n)]
    for col in range(n):
        piv = next(r for r in range(col, n) if aug[r][col] != 0)
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [v / pv for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [v - factor * w for v, w in zip(aug[r], aug[col])]
    return [aug[i][n] for i in range(n)]


def basis_pbn(knots, degree, j):
    params = [F(0)] * (len(knots) - 1)
    params = [F(0)] * ((len(knots) - 1) * degree + 1)
    params[j] = F(1)
    return PBN.from_params(knots, degree, params)


def gram_and_rhs(knots, degree, pieces):
    """Exact Gram matrix of the unique-parameter basis and <basis, f>."""
    n = (len(knots) - 1) * degree + 1
    bases = [basis_pbn(knots, degree, j) for j in range(n)]
    gram = [[F(0)] * n for _ in range(n)]
    # Exact segment formula: int_0^1 B_{i,d} B_{j,d} dt
    #   = C(d,i) C(d,j) / ((2d+1) C(2d, i+j)); scale by segment length.
    d = degree
    for s in range(len(knots) - 1):
        length = F(knots[s + 1]) - F(knots[s])
        for i in range(d + 1):
            for j in range(d + 1):
                gram[s * d + i][s * d + j] += length * F(
                    comb(d, i) * comb(d, j), (2 * d + 1) * comb(2 * d, i + j))
    rhs = []
    for a in range(n):
        total = F(0)
        breaks = sorted(set(list(knots) +
                            [x for lo, hi, _ in pieces for x in (lo, hi)]))
        for lo, hi in zip(breaks, breaks[1:]):
            if lo == hi:
                continue
            mid = (lo + hi) / 2
            s = bases[a].segment_of(mid)
            tgt = next(p for l2, h2, p in pieces if l2 <= mid <= h2)
            total += poly_integral(
                poly_mul(bases[a].segment_poly(s), tgt), lo, hi)
        rhs.append(total)
    return gram, rhs


def l2_projection(knots, degree, pieces, c1=False):
    """Exact L2-best PBN for a piecewise-polynomial target.  With
    c1=True, derivative continuity at interior knots is imposed as
    exact linear constraints (KKT system)."""
    gram, rhs = gram_and_rhs(knots, degree, pieces)
    n = len(rhs)
    if not c1:
        return PBN.from_params(knots, degree, solve_exact(gram, rhs))
    # constraint rows: derivative jump at each interior knot = 0
    rows = []
    for knot in knots[1:-1]:
        row = []
        for j in range(n):
            b = basis_pbn(knots, degree, j)
            row.append(b.derivative(knot, "right") -
                       b.derivative(knot, "left"))
        rows.append(row)
    m = len(rows)
    size = n + m
    mat = [[F(0)] * size for _ in range(size)]
    for i in range(n):
        for j in range(n):
            mat[i][j] = gram[i][j]
        for r in range(m):
            mat[i][n + r] = rows[r][i]
            mat[n + r][i] = rows[r][i]
    sol = solve_exact(mat, rhs + [F(0)] * m)
    return PBN.from_params(knots, degree, sol[:n])


def solve_float(matrix, rhs):
    n = len(rhs)
    aug = [list(matrix[i]) + [rhs[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [v / pv for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0.0:
                factor = aug[r][col]
                aug[r] = [v - factor * w for v, w in zip(aug[r], aug[col])]
    return [aug[i][n] for i in range(n)]


def l2_projection_numeric(knots, degree, f, samples_per_segment=400):
    """Float L2 projection for a general callable f (Simpson grid).
    Coefficients are floats rounded to Fraction; errors measured on
    grids, so this is a numeric oracle, not exact."""
    n = (len(knots) - 1) * degree + 1
    gram = [[0.0] * n for _ in range(n)]
    rhs = [0.0] * n
    for s in range(len(knots) - 1):
        lo, hi = float(knots[s]), float(knots[s + 1])
        m = samples_per_segment
        for q in range(m + 1):
            x = lo + (hi - lo) * q / m
            w = (hi - lo) / m * (1 if q in (0, m) else (4 if q % 2 else 2)) / 3
            t = (x - lo) / (hi - lo)
            basis = [float(bernstein_basis(degree, i, F(t).limit_denominator(10 ** 6)))
                     for i in range(degree + 1)]
            fx = f(x)
            for i in range(degree + 1):
                gi = s * degree + i
                rhs[gi] += w * basis[i] * fx
                for j in range(degree + 1):
                    gram[gi][s * degree + j] += w * basis[i] * basis[j]
    params = solve_float(gram, rhs)
    return PBN.from_params(knots, degree,
                           [F(p).limit_denominator(10 ** 9) for p in params])


def sup_error_grid(pbn, f, lo=-1.0, hi=1.0, n=4001):
    worst = 0.0
    for q in range(n):
        x = lo + (hi - lo) * q / (n - 1)
        worst = max(worst, abs(pbn.eval_float(x) - f(x)))
    return worst


def l2_error_grid(pbn, f, lo=-1.0, hi=1.0, n=4001):
    total = 0.0
    for q in range(n):
        x = lo + (hi - lo) * q / (n - 1)
        w = (hi - lo) / (n - 1) * (0.5 if q in (0, n - 1) else 1.0)
        total += w * (pbn.eval_float(x) - f(x)) ** 2
    return sqrt(total)


# ------------------------------------------------------------------ misc tools

def quantize(pbn, bits, lo=F(-1), hi=F(2)):
    """Round parameters to a uniform grid of 2^bits levels on [lo, hi]."""
    levels = 2 ** bits - 1
    step = (hi - lo) / levels
    params = []
    for p in pbn.params():
        k = round(float((p - lo) / step))
        k = max(0, min(levels, k))
        params.append(lo + k * step)
    return pbn.with_params(params)


def jacobi_eigenvalues(matrix, sweeps=100):
    """Eigenvalues of a small symmetric float matrix (cyclic Jacobi)."""
    n = len(matrix)
    a = [row[:] for row in matrix]
    for _ in range(sweeps):
        off = sqrt(sum(a[i][j] ** 2 for i in range(n) for j in range(n)
                       if i != j))
        if off < 1e-14:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(a[p][q]) < 1e-300:
                    continue
                theta = 0.5 * (a[q][q] - a[p][p]) / a[p][q]
                t = (1.0 if theta >= 0 else -1.0) / (abs(theta) +
                                                     sqrt(theta * theta + 1))
                c = 1.0 / sqrt(t * t + 1)
                s = t * c
                for k in range(n):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p] = c * akp - s * akq
                    a[k][q] = s * akp + c * akq
                for k in range(n):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k] = c * apk - s * aqk
                    a[q][k] = s * apk + c * aqk
    return sorted(a[i][i] for i in range(n))


def gram_condition(knots, degree):
    pieces = target_poly([F(0)], F(knots[0]), F(knots[-1]))
    gram, _ = gram_and_rhs(knots, degree, pieces)
    eigs = jacobi_eigenvalues([[float(v) for v in row] for row in gram])
    return eigs[-1] / eigs[0], eigs[0], eigs[-1]


def sigmoid(x):
    return 1.0 / (1.0 + exp(-x))


def runge(x):
    return 1.0 / (1.0 + 25.0 * x * x)
