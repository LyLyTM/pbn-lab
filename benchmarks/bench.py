"""Benchmarks for pbn-lab: 8 tables, exact Fraction where stated.

Run: python3 -m benchmarks.bench
"""

import math
import random
import time
from fractions import Fraction as F

from pbn.core import (
    PBN, from_sampling, gram_condition, l2_error, l2_error_grid,
    l2_projection, l2_projection_numeric, quantize, runge, sigmoid,
    sup_error_grid, target_abs_shift, target_poly, target_relu,
    target_sq_relu, uniform_knots,
)


def table1_exactness():
    print("== 1. Exactness: knot at kink vs not; sampling vs projection ==")
    knots = (F(-1), F(0), F(1))
    for name, f, tgt in [
            ("ReLU", lambda x: max(F(0), x), target_relu()),
            ("sqReLU", lambda x: max(F(0), x) ** 2, target_sq_relu())]:
        for d in (1, 2, 3, 4, 6):
            s = from_sampling(knots, d, f)
            p = l2_projection(knots, d, tgt)
            print(f"  {name} knot@0 d={d}: sampling L2={l2_error(s, tgt):.6f} "
                  f"projection L2={l2_error(p, tgt):.6f}")
    for d in (2, 4, 8):
        p = l2_projection((F(-1), F(1)), d, target_relu())
        print(f"  ReLU no knot d={d}: projection L2={l2_error(p, target_relu()):.6f}")


def table2_rates():
    print("== 2. Single segment [-1,1]: sampling vs L2 projection rates ==")
    x4 = target_poly([0, 0, 0, 0, 1])
    for d in (2, 4, 8, 16, 32, 64):
        s = from_sampling((F(-1), F(1)), d, lambda x: max(F(0), x))
        p = l2_projection((F(-1), F(1)), d, target_relu())
        sx = from_sampling((F(-1), F(1)), d, lambda x: x ** 4)
        px = l2_projection((F(-1), F(1)), d, x4)
        print(f"  d={d:2d}: ReLU samp={l2_error(s, target_relu()):.5f} "
              f"proj={l2_error(p, target_relu()):.5f} | x^4 samp="
              f"{l2_error(sx, x4):.3e} proj={l2_error(px, x4):.3e}")


def table3_budget():
    print("== 3. Fixed budget 25 params: segments x degree ==")
    tgt = target_abs_shift(F(2, 7))
    for k, d in [(24, 1), (12, 2), (8, 3), (6, 4), (4, 6), (3, 8),
                 (2, 12), (1, 24)]:
        knots = uniform_knots(F(-1), F(1), k)
        p = l2_projection(knots, d, tgt)
        pr = l2_projection_numeric(knots, d, runge, samples_per_segment=200)
        ps = l2_projection_numeric(knots, d, sigmoid, samples_per_segment=200)
        print(f"  K={k:2d} d={d:2d}: |x-2/7| L2={l2_error(p, tgt):.6f} "
              f"Runge L2={l2_error_grid(pr, runge):.3e} "
              f"sigmoid L2={l2_error_grid(ps, sigmoid):.3e}")


def table4_knots():
    print("== 4. Knot placement for kink at 1/3 (K=2) and segment sweep ==")
    tgt = target_abs_shift(F(1, 3))
    for d in (1, 2, 3, 4):
        pu = l2_projection((F(-1), F(0), F(1)), d, tgt)
        pk = l2_projection((F(-1), F(1, 3), F(1)), d, tgt)
        print(f"  d={d}: knot@0 L2={l2_error(pu, tgt):.6f} "
              f"knot@kink L2={l2_error(pk, tgt):.6f}")
    for knot in [F(0), F(1, 6), F(1, 4), F(3, 10), F(1, 3), F(2, 5), F(1, 2)]:
        p = l2_projection((F(-1), knot, F(1)), 3, tgt)
        print(f"  knot={str(knot):>4} dist={float(abs(knot - F(1, 3))):.3f} "
              f"L2={l2_error(p, tgt):.6f}")
    tgt2 = target_abs_shift(F(2, 7))
    for k in (2, 4, 8, 16, 32):
        for d in (1, 3):
            p = l2_projection(uniform_knots(F(-1), F(1), k), d, tgt2)
            print(f"  kink 2/7 K={k:2d} d={d}: L2={l2_error(p, tgt2):.6f}")


def table5_c1():
    print("== 5. C0 vs C1 (derivative continuity) cost ==")
    for name, tgt in [("ReLU", target_relu()), ("sqReLU", target_sq_relu()),
                      ("x^4", target_poly([0, 0, 0, 0, 1]))]:
        for k, d in [(2, 2), (2, 3), (4, 3)]:
            knots = uniform_knots(F(-1), F(1), k)
            p0 = l2_projection(knots, d, tgt)
            p1 = l2_projection(knots, d, tgt, c1=True)
            jumps = [round(float(j), 4) for j in p0.derivative_jumps()]
            print(f"  {name} K={k} d={d}: C0 L2={l2_error(p0, tgt):.6f} "
                  f"C1 L2={l2_error(p1, tgt):.6f} C0 jumps={jumps}")
    for k in (2, 4, 8, 16):
        p = l2_projection(uniform_knots(F(-1), F(1), k), 3,
                          target_poly([0, 0, 0, 0, 1]))
        print(f"  x^4 d=3 K={k}: jump={float(p.derivative_jumps()[0]):.6f} "
              f"(32/(7K^3)={32 / (7 * k ** 3):.6f})")


def table6_perturb_quantize():
    print("== 6. Coefficient perturbation and quantization ==")
    knots = uniform_knots(F(-1), F(1), 4)
    base = l2_projection_numeric(knots, 3, sigmoid)
    rng = random.Random(1)
    delta = F(1, 20)
    worst = 0.0
    mid_ratios = []
    for _ in range(200):
        pert = [p + rng.choice([-1, 1]) * delta for p in base.params()]
        q = base.with_params(pert)
        worst = max(worst, sup_error_grid(
            q, lambda x: base.eval_float(x), n=801))
        # segment midpoints: basis spread over d+1 coefficients
        mid_ratios.append(abs(q.eval_float(0.25) - base.eval_float(0.25))
                          / float(delta))
    print(f"  perturb +-{float(delta)}: worst sup={worst:.5f} (=delta, at knots) "
          f"midpoint ratio mean={sum(mid_ratios) / len(mid_ratios):.3f}")
    for d in (3, 6, 12, 24):
        print(f"  monomial basis degree {d}: same perturbation amplifies "
              f"up to {d + 1}x at x=1; Bernstein <= 1x everywhere")
    for bits in range(4, 13, 2):
        q = quantize(base, bits, lo=F(0), hi=F(1))
        print(f"  quantize {bits:2d} bits: L2={l2_error_grid(q, sigmoid, n=801):.3e} "
              f"sup={sup_error_grid(q, sigmoid, n=801):.3e}")


def table7_shape_extrapolation():
    print("== 7. Monotonicity/convexity census + extrapolation ==")
    rng = random.Random(2)
    mono_fn = nonmono_coeff_mono = 0
    conv_fn = nonconv_coeff_conv = 0
    for _ in range(400):
        coeffs = [F(rng.randint(-4, 8), 4) for _ in range(5)]
        p = PBN.from_params((F(-1), F(1)), 4, coeffs)
        derivs = [float(p.derivative(F(q, 200))) for q in range(-200, 201, 10)]
        is_mono = all(v >= -1e-9 for v in derivs)
        is_conv = all(derivs[i + 1] >= derivs[i] - 1e-9
                      for i in range(len(derivs) - 1))
        diffs = [coeffs[i + 1] - coeffs[i] for i in range(4)]
        sd = [coeffs[i + 2] - 2 * coeffs[i + 1] + coeffs[i] for i in range(3)]
        if is_mono:
            mono_fn += 1
            if not all(x >= 0 for x in diffs):
                nonmono_coeff_mono += 1
        if is_conv:
            conv_fn += 1
            if not all(x >= 0 for x in sd):
                nonconv_coeff_conv += 1
    print(f"  400 random coeff vectors d=4: monotone fn={mono_fn} "
          f"(nonmonotone coeffs: {nonmono_coeff_mono}), convex fn={conv_fn} "
          f"(nonconvex coeffs: {nonconv_coeff_conv})")
    for k, d in [(2, 3), (1, 6), (1, 12)]:
        p = l2_projection(uniform_knots(F(-1), F(1), k), d, target_relu())
        vals = [round(float(p.eval(F(x))), 3) for x in (F(3, 2), F(2), F(3), F(-2))]
        print(f"  ReLU fit K={k} d={d}: extrap x=1.5,2,3,-2 -> {vals}")
    knots = uniform_knots(F(-1), F(1), 4)
    p = l2_projection_numeric(knots, 3, sigmoid)
    print("  sigmoid fit K=4 d=3: extrap x=2,3,5,10 -> "
          f"{[round(p.eval_float(x), 3) for x in (2, 3, 5, 10)]} "
          f"true {[round(sigmoid(x), 3) for x in (2, 3, 5, 10)]}; "
          f"x=-2,-3,-5 -> {[round(p.eval_float(x), 3) for x in (-2, -3, -5)]}")


def table8_gram_gradient():
    print("== 8. Gram conditioning and gradient locality ==")
    for k, d in [(1, 1), (1, 2), (1, 3), (1, 4), (1, 6), (1, 8), (1, 12),
                 (4, 3), (8, 3), (12, 2), (24, 1)]:
        cond, lo, _ = gram_condition(uniform_knots(F(-1), F(1), k), d)
        print(f"  K={k:2d} d={d:2d}: cond={cond:.3e} eigmin={lo:.3e}")
    knots = uniform_knots(F(-1), F(1), 8)
    p = l2_projection(knots, 3, target_relu())
    g = p.gradient(F(1, 10))
    print(f"  gradient at x=0.1 (K=8,d=3): nonzero="
          f"{sum(1 for v in g if v != 0)}/{len(g)} sum={sum(g)} "
          f"max={float(max(g)):.3f}")


def main():
    start = time.time()
    table1_exactness()
    table2_rates()
    table3_budget()
    table4_knots()
    table5_c1()
    table6_perturb_quantize()
    table7_shape_extrapolation()
    table8_gram_gradient()
    print(f"total {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
