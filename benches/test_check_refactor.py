"""Cross-check exact sparse residual accumulation on small binary64 inputs."""
from contextlib import redirect_stdout
import csv
from fractions import Fraction
import io
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.sparse import csc_matrix

from check_refactor import MODES, Suite, audit, first_rhs_errors, panel_summary, residual_magnitudes


def reference(row, x, b):
    # Independent reference, working in rational real and imaginary parts.
    b = complex(b)
    r, i = Fraction(b.real), Fraction(b.imag)
    for a, v in zip(row, x):
        a, v = complex(a), complex(v)
        ar, ai = Fraction(a.real), Fraction(a.imag)
        vr, vi = Fraction(v.real), Fraction(v.imag)
        r -= ar * vr - ai * vi
        i -= ar * vi + ai * vr
    return math.hypot(float(r), float(i))


class ResidualTest(unittest.TestCase):
    def test_cancellation_and_worst_row(self):
        a = csc_matrix([[1e30, 2., -1e30], [0., 1., 0.], [0., 0., 1.]])
        x = np.ones(3)
        b = np.array([4., 1.125, 1.])
        numbers = first_rhs_errors(a, x, b, a @ x)
        self.assertEqual(numbers["rhs_row"], 0)
        self.assertEqual(numbers["rhs_relative"], 0.5)
        self.assertEqual(numbers["component_row"], 1)
        self.assertEqual(numbers["componentwise"], 0.125 / 2.125)

    def test_audit_checks_residual_and_every_refactor_operation(self):
        suite = Suite({"probe": dict(sha256="b" * 64, n=3)}, {}, True)
        rows = []
        for mode in MODES:
            row = dict(id="probe", mtx_sha256="b" * 64, library_sha256="a" * 64,
                       threads=2, request=mode, status="solved", n=3, rhs_relative=0.,
                       rhs_row=1, rhs_spmv=0., componentwise=1e-10, component_row=2,
                       component_residual=1e-10, component_scale=1.)
            for key in suite.solves:
                row.update({"eta_" + key: 1e-15, "row_spmv_" + key: 1e-10, "precision_" + key: mode})
            rows.append(row)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            path = Path(tmp) / "probe.csv"

            def check(strict):
                with path.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=suite.fields)
                    writer.writeheader()
                    writer.writerows(rows)
                audit(path, suite, require_rowwise=strict)

            check(True)
            for key in suite.solves:
                field = "row_spmv_" + key
                rows[1][field] = 1.01e-10
                check(False)
                with self.assertRaisesRegex(ValueError, "fp32 rowwise"):
                    check(True)
                rows[1][field] = 1e-10
            rows[0].update(componentwise=1., component_residual=1.)
            with self.assertRaisesRegex(ValueError, "fp64 rowwise"):
                check(True)
            rows[0].update(component_residual=0.)
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                check(False)

    def test_panel_storage_tracks_promotion_and_values_changes(self):
        suite = Suite({}, {}, True)
        row = dict(id="a/b", request="fp32", status="solved", library_sha256="hash")
        lines = []
        for i, key in enumerate(suite.solves):
            if i in (0, 1, 3):
                size, precision = [(12, "Fp32"), (24, "Fp64Fallback")][int(i > 0)]
                lines.append(f"[native-lu complex] stored_entries=2 panel_bytes={size} "
                             f"capacity_bytes=32 precision={precision}")
            row["precision_" + key] = "fp64_fallback" if i else "fp32"
            lines.append(f"[check_refactor] a/b fp32 {key} hash")
        totals = panel_summary(lines, [row])
        self.assertEqual(totals["fp32", "initial_n"], [32, 12, 32])
        self.assertEqual(totals["fp32", "changed_h"], [32, 24, 32])
        for i in range(len(lines)):
            with self.assertRaises(ValueError):
                panel_summary(lines[:i] + lines[i+1:], [row])
        for field in ("panel_bytes=64", "panel_bytes=13"):
            with self.assertRaisesRegex(ValueError, "footprint"):
                panel_summary([lines[0].replace("panel_bytes=12", field), *lines[1:]], [row])

    def test_binary64_products(self):
        rng = np.random.default_rng(413)
        sub = np.nextafter(0., 1.)
        for complex_values in (False, True):
            def values(n):
                y = np.ldexp(rng.normal(size=n), rng.integers(-300, 300, size=n))
                if complex_values:
                    y = y + 1j * np.ldexp(rng.normal(size=n), rng.integers(-300, 300, size=n))
                return y

            a = values((19, 19))
            a[rng.uniform(size=a.shape) < 0.6] = 0.
            a[0, :] = 0.
            a[0, :3] = [sub, -sub, sub]
            a[1, :] = 0.
            a[1, :3] = [1e300, 2., -1e300]
            x, b = values(19), values(19)
            x[:3] = 1.
            b[:2] = 0.
            expected = [reference(row, x, rhs) for row, rhs in zip(a, b)]
            np.testing.assert_array_equal(residual_magnitudes(csc_matrix(a), x, b), expected)


if __name__ == "__main__":
    unittest.main()
