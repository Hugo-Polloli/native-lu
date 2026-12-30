"""Python finite-difference tests for reverse-mode backward() in native-lu."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import numpy as np
import scipy.sparse as sp
from native_lu import NativeLuSolver, splu


class BackwardTests(unittest.TestCase):
    def test_real_backward_finite_diff(self):
        n = 14
        rng = np.random.default_rng(42)
        a = rng.standard_normal((n, n)) * 0.25
        for i in range(n):
            a[i, i] = 3.5 if i % 2 == 0 else -2.8
        a_csc = sp.csc_matrix(a)
        a_csc.sort_indices()
        b = rng.standard_normal(n)
        w = np.linspace(0.5, 1.5, n)
        c = np.linspace(-0.4, 0.5, n)

        def loss_and_grad(x):
            return float(0.5 * np.sum(w * x * x) + np.sum(c * np.sin(x))), w * x + c * np.cos(x)

        with splu(a_csc, num_threads=1) as lu:
            x = lu.solve(b)
            _, gx = loss_and_grad(x)
            ga_csc, gb = lu.backward(x, gx)
            self.assertEqual(ga_csc.shape, (n, n))
            np.testing.assert_array_equal(ga_csc.indptr, a_csc.indptr)
            np.testing.assert_array_equal(ga_csc.indices, a_csc.indices)

            eps = 1e-4

            def fd4(f):
                return (8.0 * (f(eps) - f(-eps)) - (f(2 * eps) - f(-2 * eps))) / (12.0 * eps)

            scale_b = max(float(np.max(np.abs(gb))), 1.0)
            for i in range(n):
                def eval_b(d, i=i):
                    bp = b.copy()
                    bp[i] += d
                    return loss_and_grad(lu.solve(bp))[0]

                fd = fd4(eval_b)
                self.assertLess(abs(gb[i] - fd) / max(abs(fd), abs(gb[i]), 1e-2 * scale_b), 1e-9)

            scale_a = max(float(np.max(np.abs(ga_csc.data))), 1.0)
            vals = a_csc.data.copy()
            for p in range(len(vals)):
                orig = vals[p]

                def eval_a(d, p=p, orig=orig):
                    vals[p] = orig + d
                    lu.refactor(vals)
                    return loss_and_grad(lu.solve(b))[0]

                fd = fd4(eval_a)
                vals[p] = orig
                self.assertLess(
                    abs(ga_csc.data[p] - fd) / max(abs(fd), abs(ga_csc.data[p]), 1e-2 * scale_a),
                    1e-9,
                )

    def test_complex_backward_finite_diff(self):
        n = 12
        rng = np.random.default_rng(99)
        a = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) * 0.2
        for i in range(n):
            a[i, i] = (3.4 + 0.4j) if i % 2 == 0 else (-2.9 - 0.3j)
        a_csc = sp.csc_matrix(a)
        a_csc.sort_indices()
        b = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        w = np.linspace(0.6, 1.4, n)
        c = rng.standard_normal(n) + 1j * rng.standard_normal(n)

        def closs(v):
            return float(np.sum(w * (v.real**2 + v.imag**2)) + np.sum((c.conj() * v).real))

        with splu(a_csc, num_threads=1) as lu:
            x = lu.solve(b)
            gx = 2.0 * w * x + c
            ga_csc, gb = lu.backward(x, gx)

            eps = 1e-4

            def fd4(f):
                return (8.0 * (f(eps) - f(-eps)) - (f(2 * eps) - f(-2 * eps))) / (12.0 * eps)

            scale_b = max(float(np.max(np.abs(gb))), 1.0)
            for i in range(n):
                def eval_b_re(d, i=i):
                    bp = b.copy()
                    bp[i] += d
                    return closs(lu.solve(bp))

                def eval_b_im(d, i=i):
                    bp = b.copy()
                    bp[i] += 1j * d
                    return closs(lu.solve(bp))

                fd = fd4(eval_b_re) + 1j * fd4(eval_b_im)
                self.assertLess(abs(gb[i] - fd) / max(abs(fd), abs(gb[i]), 1e-2 * scale_b), 1e-9)

            scale_a = max(float(np.max(np.abs(ga_csc.data))), 1.0)
            vals = a_csc.data.copy()
            for p in range(len(vals)):
                orig = vals[p]

                def eval_a(d, p=p, orig=orig):
                    vals[p] = orig + d
                    lu.refactor(vals)
                    return closs(lu.solve(b))

                fd = fd4(eval_a) + 1j * fd4(lambda d: eval_a(1j * d))
                vals[p] = orig
                self.assertLess(
                    abs(ga_csc.data[p] - fd) / max(abs(fd), abs(ga_csc.data[p]), 1e-2 * scale_a),
                    1e-9,
                )

        # Also test direct NativeLuSolver.backward
        with NativeLuSolver(num_threads=1) as solver:
            solver.analyze_and_factor(n, a_csc.indptr, a_csc.indices, a_csc.data)
            x2 = solver.solve(b)
            ga2, gb2 = solver.backward(x2, 2.0 * w * x2 + c)
            np.testing.assert_allclose(ga2, ga_csc.data, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(gb2, gb, rtol=1e-13, atol=1e-13)


if __name__ == "__main__":
    unittest.main()
