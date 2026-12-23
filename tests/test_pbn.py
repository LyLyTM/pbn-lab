import random
import unittest
from fractions import Fraction as F

from pbn.core import (
    PBN, bernstein_basis, from_piecewise_poly, from_sampling,
    gram_condition, greville_points, l2_error, l2_error_sq, l2_projection,
    l2_projection_numeric, poly_to_bernstein, quantize, runge, sigmoid,
    sup_error_grid, target_abs_shift, target_leaky, target_poly,
    target_relu, target_sq_relu, uniform_knots,
)


class TestExactness(unittest.TestCase):
    def test_partition_of_unity(self):
        for d in range(1, 9):
            for t in [F(0), F(1, 3), F(1, 2), F(1)]:
                self.assertEqual(
                    sum(bernstein_basis(d, i, t) for i in range(d + 1)), 1)

    def test_relu_exact_with_knot_any_degree_sampling(self):
        knots = (F(-1), F(0), F(1))
        for d in range(1, 8):
            p = from_sampling(knots, d, lambda x: max(F(0), x))
            self.assertEqual(l2_error_sq(p, target_relu()), 0)

    def test_leaky_exact_with_knot(self):
        knots = (F(-1), F(0), F(1))
        alpha = F(1, 10)
        p = from_sampling(knots, 3, lambda x: x if x > 0 else alpha * x)
        self.assertEqual(l2_error_sq(p, target_leaky(alpha)), 0)

    def test_relu_not_exact_without_knot(self):
        for d in range(1, 9):
            p = l2_projection((F(-1), F(1)), d, target_relu())
            self.assertGreater(l2_error_sq(p, target_relu()), 0)

    def test_sqrelu_sampling_not_exact_but_projection_is(self):
        knots = (F(-1), F(0), F(1))
        for d in range(2, 7):
            s = from_sampling(knots, d, lambda x: max(F(0), x) ** 2)
            p = l2_projection(knots, d, target_sq_relu())
            self.assertGreater(l2_error_sq(s, target_sq_relu()), 0)
            self.assertEqual(l2_error_sq(p, target_sq_relu()), 0)

    def test_sqrelu_sampling_error_scales_one_over_d(self):
        knots = (F(-1), F(0), F(1))
        errs = [l2_error(from_sampling(knots, d, lambda x: max(F(0), x) ** 2),
                         target_sq_relu()) for d in (2, 4, 8)]
        self.assertAlmostEqual(errs[0] / errs[1], 2.0, places=9)
        self.assertAlmostEqual(errs[1] / errs[2], 2.0, places=9)

    def test_exact_coefficients_for_polynomial_pieces(self):
        knots = (F(-1), F(0), F(1))
        p = from_piecewise_poly(knots, 3, [[F(0)], [F(0), F(0), F(1)]])
        self.assertEqual(l2_error_sq(p, target_sq_relu()), 0)

    def test_poly_to_bernstein_alternating(self):
        # x^d on [-1,1] (t=(x+1)/2) has Bernstein coefficients (-1)^(d-i)
        from pbn.core import poly_shift_scale
        for d in (2, 4, 8):
            coeffs = poly_to_bernstein(
                poly_shift_scale([F(0)] * d + [F(1)], F(-1), F(2)), d)
            self.assertEqual(coeffs, [F((-1) ** (d - i)) for i in range(d + 1)])

    def test_c0_enforced(self):
        with self.assertRaises(ValueError):
            PBN((F(-1), F(0), F(1)), 2, [[0, 0, 1], [2, 0, 0]])

    def test_param_count_and_roundtrip(self):
        knots = uniform_knots(F(-1), F(1), 4)
        p = from_sampling(knots, 3, lambda x: x * x)
        self.assertEqual(p.n_params, 13)
        self.assertEqual(p.with_params(p.params()).params(), p.params())
        self.assertEqual(len(greville_points(knots, 3)), 13)


class TestApproximation(unittest.TestCase):
    def test_projection_beats_sampling_relu(self):
        for d in (2, 4, 8, 16):
            s = from_sampling((F(-1), F(1)), d, lambda x: max(F(0), x))
            p = l2_projection((F(-1), F(1)), d, target_relu())
            self.assertLess(l2_error(p, target_relu()),
                            l2_error(s, target_relu()) / 3)

    def test_projection_exact_for_x4_degree4(self):
        p = l2_projection((F(-1), F(1)), 4, target_poly([0, 0, 0, 0, 1]))
        self.assertEqual(l2_error_sq(p, target_poly([0, 0, 0, 0, 1])), 0)
        s = from_sampling((F(-1), F(1)), 4, lambda x: x ** 4)
        self.assertGreater(l2_error(s, target_poly([0, 0, 0, 0, 1])), 0.3)

    def test_knot_at_kink_exact_misaligned_not(self):
        tgt = target_abs_shift(F(1, 3))
        p = l2_projection((F(-1), F(1, 3), F(1)), 2, tgt)
        self.assertEqual(l2_error_sq(p, tgt), 0)
        q = l2_projection((F(-1), F(0), F(1)), 2, tgt)
        self.assertGreater(l2_error(q, tgt), 0.04)

    def test_more_segments_help_misaligned_kink(self):
        tgt = target_abs_shift(F(2, 7))
        errs = [l2_error(l2_projection(uniform_knots(F(-1), F(1), k), 3, tgt),
                         tgt) for k in (2, 4, 8, 16)]
        self.assertEqual(errs, sorted(errs, reverse=True))

    def test_c1_constraint_costs_for_relu_free_for_sqrelu(self):
        knots = (F(-1), F(0), F(1))
        p1 = l2_projection(knots, 3, target_relu(), c1=True)
        self.assertGreater(l2_error(p1, target_relu()), 0.015)
        self.assertEqual(p1.derivative_jumps(), [F(0)])
        q1 = l2_projection(knots, 3, target_sq_relu(), c1=True)
        self.assertEqual(l2_error_sq(q1, target_sq_relu()), 0)

    def test_derivative_jump_relu_is_one(self):
        p = from_sampling((F(-1), F(0), F(1)), 4, lambda x: max(F(0), x))
        self.assertEqual(p.derivative_jumps(), [F(1)])

    def test_sqrelu_sampling_spurious_derivative(self):
        for d in (2, 4):
            s = from_sampling((F(-1), F(0), F(1)), d,
                              lambda x: max(F(0), x) ** 2)
            self.assertEqual(s.derivative(F(0), "right"), F(1, d))
            self.assertEqual(s.derivative(F(0), "left"), F(0))

    def test_numeric_projection_sigmoid(self):
        knots = uniform_knots(F(-1), F(1), 4)
        p = l2_projection_numeric(knots, 3, sigmoid)
        self.assertLess(sup_error_grid(p, sigmoid, n=801), 1e-5)


class TestStability(unittest.TestCase):
    def test_perturbation_sup_bound(self):
        knots = uniform_knots(F(-1), F(1), 4)
        base = l2_projection_numeric(knots, 3, sigmoid)
        rng = random.Random(1)
        delta = F(1, 20)
        for _ in range(50):
            pert = [p + rng.choice([-1, 1]) * delta for p in base.params()]
            q = base.with_params(pert)
            err = sup_error_grid(q, lambda x: base.eval_float(x), n=801)
            self.assertLessEqual(err, float(delta) + 1e-9)

    def test_quantization_error_halves_per_bit(self):
        knots = uniform_knots(F(-1), F(1), 4)
        base = l2_projection_numeric(knots, 3, sigmoid)
        errs = [sup_error_grid(quantize(base, b, lo=F(0), hi=F(1)),
                               sigmoid, n=401) for b in (6, 8, 10)]
        self.assertGreater(errs[0] / errs[1], 3.0)
        self.assertGreater(errs[1] / errs[2], 3.0)

    def test_gradient_sparse_partition(self):
        knots = uniform_knots(F(-1), F(1), 8)
        p = l2_projection(knots, 3, target_relu())
        g = p.gradient(F(1, 10))
        self.assertEqual(sum(1 for v in g if v != 0), 4)
        self.assertEqual(sum(g), 1)
        self.assertTrue(all(0 <= v <= 1 for v in g))

    def test_monotone_coefficients_imply_monotone(self):
        rng = random.Random(5)
        for _ in range(100):
            coeffs = sorted(F(rng.randint(-4, 8), 4) for _ in range(5))
            p = PBN.from_params((F(-1), F(1)), 4, coeffs)
            derivs = [float(p.derivative(F(q, 100))) for q in range(-100, 101, 5)]
            self.assertTrue(all(v >= -1e-9 for v in derivs))

    def test_extrapolation_single_segment_blows_up(self):
        p = l2_projection((F(-1), F(1)), 12, target_relu())
        self.assertGreater(abs(float(p.eval(F(2)))), 1000)
        q = l2_projection((F(-1), F(0), F(1)), 3, target_relu())
        self.assertEqual(q.eval(F(3)), 3)
        self.assertEqual(q.eval(F(-2)), 0)

    def test_gram_condition_grows_with_degree(self):
        c3, _, _ = gram_condition((F(-1), F(1)), 3)
        c8, _, _ = gram_condition((F(-1), F(1)), 8)
        c_piece, _, _ = gram_condition(uniform_knots(F(-1), F(1), 8), 3)
        self.assertGreater(c8, 100 * c3)
        self.assertLess(c_piece, 2 * c3)

    def test_value_inside_coefficient_range(self):
        rng = random.Random(7)
        coeffs = [F(rng.randint(-8, 8), 4) for _ in range(6)]
        p = PBN.from_params((F(-1), F(1)), 5, coeffs)
        for q in range(-20, 21):
            v = p.eval(F(q, 20))
            self.assertTrue(min(coeffs) <= v <= max(coeffs))


if __name__ == "__main__":
    unittest.main()
