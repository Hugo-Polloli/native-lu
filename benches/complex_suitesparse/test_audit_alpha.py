"""Protocol tests with short, synthetic records. No cloud data is required."""
import unittest
from unittest.mock import patch
import csv
import json
from pathlib import Path
import tempfile

import audit_alpha as audit

CASE = next(k for k in audit.CASES if k.endswith("/Chevron1"))


def samples(solver="current", reuse=False):
    order = audit.solvers(CASE, reuse)
    series = []
    for j in range(4):
        r = dict(id=CASE, n=100, nnz=211, structural_rank=100, mtx_sha256=audit.HASHES[CASE],
                 solver=solver, repeat=j - 1, order=(order.index(solver) - j) % len(order),
                 status="gold", reason="", elapsed_s=(j + 1) * 0.1, analyze_ms=2, numeric_ms=3,
                 solve_ms=1, total_ms=6, factor_ms=5, mkl_perturbed=0, ir_steps=0)
        if reuse:
            r.update(refactor_ms=3, initial_solve_ms=1, solve8_ms=4, separate8_ms=8,
                     block_first=j % 2, ir_steps_initial=0, mkl_perturbed_initial=0, ir_steps8=0)
        for suffix in ("", "8", "_initial", "_separate") if reuse else ("",):
            r["x_inf" + suffix] = 2.
            r["eta" + suffix] = 1e-15
            r["rel_res" + suffix] = 1e-12
        for field in ("used", "factor", "initial", "refactor", "separate", "8"):
            r["precision" + ("" if field == "8" else "_") + field] = "fp64"
        series.append(r)
    return series


class ProtocolTest(unittest.TestCase):
    def test_worker_crashes_and_affinity_changes_are_never_numerical_rejections(self):
        for message in (
            "RuntimeError solver exited without a result, exitcode=-11",
            "RuntimeError worker affinity changed", "RuntimeError PARDISO thread limit changed",
            "RuntimeError RuntimeError PARDISO phase 22 code -2", "worker setup: TimeoutError setup",
            "RuntimeError ValueError backward error 1e-13, relative residual 0.1, |x| 1",
        ):
            rows = samples("pardiso")[:2]
            rows[-1].update(status="error", reason=message)
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, "worker failure"):
                audit.audit_series(rows, CASE, "pardiso", False)
        rows[-1]["reason"] = "RuntimeError ValueError backward error 2e-8, relative residual 0.1, |x| 1"
        self.assertEqual(audit.audit_series(rows, CASE, "pardiso", False), ("error", None))
        rows[-1].update(status="timeout", reason="60 s total")
        self.assertEqual(audit.audit_series(rows, CASE, "pardiso", False, uniform_budget=60.0),
                         ("timeout", None))

    def test_schema_timer_and_iteration_checks(self):
        import io
        for fields, reuse in ((audit.COLD_FIELDS, False), (audit.REUSE_FIELDS, True)):
            for bad in (fields[:-1], fields + ["solver"], list(reversed(fields))):
                with self.assertRaisesRegex(ValueError, "CSV header"):
                    list(audit.csv_rows(io.StringIO(",".join(bad) + "\n"), reuse))
            with self.assertRaisesRegex(ValueError, "truncated"):
                list(audit.csv_rows(io.StringIO(",".join(fields) + "\nx,y\n"), reuse))
        for key, value in [("elapsed_s", 0.001), ("numeric_ms", 5.), ("ir_steps", 1.5)]:
            rows = samples()
            rows[0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.audit_series(rows, CASE, "current", False)

    def test_residual_only_series_never_enters_a_paired_score(self):
        rows = sorted([r for solver in audit.solvers(CASE, False) for r in samples(solver)],
                      key=lambda r: (r["repeat"], r["order"]))
        for row in rows:
            row["structural_rank"] = row["n"] - 1
            if row["solver"].endswith("_fp32"):
                row.update(precision_used="fp32", precision_factor="fp32")
        with tempfile.TemporaryDirectory() as tmp, patch.object(audit, "CASES", {CASE: "complex"}), \
                patch.object(audit, "metadata", return_value={}):
            with (Path(tmp) / "results_alpha_xeon.csv").open("w", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=audit.COLD_FIELDS, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)
            peaks = {}
            _, _, results, _ = audit.read_suite(Path(tmp), "xeon", False, rhs_peaks=peaks)
            self.assertFalse(peaks)
            self.assertEqual(set(results.values()), {("residual_only", None)})
            self.assertIsNone(audit.summarize(results, "complex", "current", "pardiso"))

    def test_budget_and_shared_support(self):
        before = samples("baseline")
        before[-1]["elapsed_s"] = 61.
        results = {(CASE, solver): audit.audit_series(rows, CASE, solver, False)
                   for solver, rows in (("current", samples()), ("baseline", before))}
        self.assertEqual(results[CASE, "baseline"][0], "over_60s")
        self.assertIsNone(audit.summarize(results, "complex", "current", "baseline"))
        result = audit.summarize(results, "complex", "current", "baseline", extended=True)
        self.assertEqual((result["pairs"], result["geometric"], result["summed"]), (1, 1., 1.))
        with self.assertRaises(ValueError):
            audit.summarize(results, "complex", "current", "pardiso", extended=True)

    def test_no_partial_series_and_no_results_after_error(self):
        rows = samples()
        with self.assertRaises(ValueError):
            audit.audit_series(rows[:-1], CASE, "current", False)
        rows[1].update(status="timeout", reason="120 s total")
        with self.assertRaises(ValueError):
            audit.audit_series(rows, CASE, "current", False)
        self.assertEqual(audit.audit_series(rows[:2], CASE, "current", False), ("timeout", None))

    def test_warmup_and_every_batch_are_checked(self):
        for index, key, value in [(0, "eta", 1e-7), (0, "eta_initial", float("nan")),
                                  (2, "eta8", float("inf")), (2, "eta_separate", 1.1e-10),
                                  (1, "order", 0), (1, "block_first", 0), (1, "elapsed_s", 0.1001),
                                  (3, "precision_separate", "fp32")]:
            with self.subTest(key=key):
                rows = samples(reuse=True)
                rows[index][key] = value
                with self.assertRaises(ValueError):
                    audit.audit_series(rows, CASE, "current", True)

    def test_only_timed_trials_enter_median(self):
        rows = samples(reuse=True)
        for row, t in zip(rows, (22, 1, 3, 5)):
            row["solve8_ms"] = t
        results = {(CASE, "current"): audit.audit_series(rows, CASE, "current", True)}
        result = audit.summarize(results, "complex", "current", "current", "solve8_ms",
                                 reference_metric="separate8_ms")
        self.assertEqual(result["candidate_ms"], 3)
        self.assertAlmostEqual(result["geometric"], 8 / 3)

    def test_decoded_affinity_builds_and_versions(self):
        env = dict(
            machine="c4-standard-16", cpu="Intel Xeon Platinum 8581C", affinity=list(range(8)),
            cpu_socket_core=[[c, 0, c] for c in range(8)],
            binaries={key: dict(version="1.3.0-alpha.1" if key == "current" else "1.3.0",
                                sha256=str(i) * 64, simd=2)
                      for i, key in enumerate(("current", "baseline", "baseline_fp32"))},
            mtype=13, mtype_real=11, iparm=audit.IPARM, pardiso_noir_iparm={**audit.IPARM, 7: 0},
            mkl_smoke="2026.3 lp64 intel_thread Dyn:0 NThr:8 mtype=13 phases=11,22,33,-1 iparm[26]=1 passed", repeats=3,
            timeout_s=60, version_timeout_s=120, gold=1e-10,
            native_lu="1.3.0-alpha.1", baseline="a0e182e",
            baseline_fp32="a0e182e without MXCSR guard", source_sha256="a" * 64,
            start_utc="2026-12-29T11:00:00Z", finish_utc="2026-12-29T12:00:00Z",
            variables=dict(RUSTFLAGS="-C target-cpu=native -D warnings", MKL_NUM_THREADS="8",
                           OMP_NUM_THREADS="8", OPENBLAS_NUM_THREADS="1", MKL_DYNAMIC="FALSE",
                           MKL_VERBOSE="0", OMP_WAIT_POLICY="PASSIVE"),
            klu="libklu2 test", klu_sha256="b" * 64, single_cpu=0, update="two_outer_products_v1",
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "env.json"

            def read():
                p.write_text(json.dumps(env))
                return audit.metadata(p, "xeon", True)

            self.assertEqual(read()["affinity"], list(range(8)))
            env["cpu_socket_core"][-1][-1] = 6
            with self.assertRaisesRegex(ValueError, "distinct physical"):
                read()
            env["cpu_socket_core"][-1][-1] = 7
            env["binaries"]["baseline_fp32"]["sha256"] = "1" * 64
            with self.assertRaisesRegex(ValueError, "duplicate native binary"):
                read()

            for k in ("baseline", "baseline_fp32", "pardiso_noir_iparm", "mtype_real"):
                del env[k]
            env.update(solvers=["current", "pardiso"], binaries={"current": env["binaries"]["current"]},
                       mkl_layers=["LP64", "INTEL"], profiling=False)
            p.write_text(json.dumps(env))
            with self.assertRaisesRegex(ValueError, "protocol"):
                audit.metadata(p, "xeon", False, confirm=True)
            env["version_timeout_s"] = 60
            p.write_text(json.dumps(env))
            self.assertEqual(audit.metadata(p, "xeon", False, confirm=True)["mtype"], 13)
            env["solvers"].reverse()
            p.write_text(json.dumps(env))
            with self.assertRaisesRegex(ValueError, "confirmation schedule"):
                audit.metadata(p, "xeon", False, confirm=True)

    def test_confirmation_rotation_and_equal_deadlines(self):
        order = ["current", "pardiso"]
        rows = []
        for j in range(4):
            for i, solver in enumerate(order[j % 2:] + order[:j % 2]):
                row = samples(solver)[j]
                row["order"] = i
                rows.append(row)
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            audit, "CASES", {CASE: "complex", "IBM_EDA/dc1": "real"}
        ), patch.object(audit, "metadata", return_value={}):
            def read():
                with (Path(tmp) / "results_confirm_xeon.csv").open("w", newline="") as out:
                    writer = csv.DictWriter(out, fieldnames=audit.COLD_FIELDS, extrasaction="ignore")
                    writer.writeheader()
                    writer.writerows(rows)
                return audit.read_suite(Path(tmp), "xeon", False, confirm=True)

            self.assertEqual(read()[-1], {})
            self.assertEqual(rows[-1]["solver"], "current")
            rows[-1]["elapsed_s"] = 60.01
            with self.assertRaisesRegex(ValueError, "cumulative budget"):
                read()
            rows[-1]["elapsed_s"] = 59.99
            rows[-1]["solver"] = "current_fp32"
            with self.assertRaisesRegex(ValueError, "current_fp32"):
                read()

    def test_precision_change_excludes_speedup_and_real_circuits_have_controls(self):
        for case in ("IBM_EDA/dc1", "Rajat/rajat29"):
            self.assertEqual(audit.solvers(case, True),
                             ["current", "pardiso", "baseline", "current_fp32", "baseline_fp32",
                              "pardiso_noir", "klu", "current_1t", "baseline_1t"])
        rows = samples("current_fp32", reuse=True)
        for r in rows:
            for k in r:
                if k.startswith("precision"):
                    r[k] = "fp32"
        rows[-1]["precision_separate"] = "fp64_fallback"
        series = audit.audit_series(rows, CASE, "current_fp32", True)
        result = audit.summarize({(CASE, "current_fp32"): series}, "complex", "current_fp32",
                                 "current_fp32", "solve8_ms", reference_metric="separate8_ms")
        self.assertIsNone(result)

    def test_sensitivity_uses_the_same_gold_pairs_and_timed_rounds(self):
        second = next(k for k in audit.CASES if k.endswith("/Chevron2"))
        results = {}
        for case, own, other in [(CASE, (2, 4, 8), (4, 8, 16)), (second, (8, 8, 8), (16, 8, 4))]:
            for solver, times in (("current", own), ("pardiso", other)):
                results[case, solver] = ("gold", [{"total_ms": v} for v in times])
        result = audit.cold_sensitivity(results, "complex")
        self.assertAlmostEqual(result["rounds"][0][0], 2.)
        self.assertAlmostEqual(result["rounds"][1][0], 2. ** .5)
        self.assertAlmostEqual(result["rounds"][2][0], 1.)
        self.assertEqual([x[1] for x in result["rounds"]], [2., 16 / 12, 20 / 16])
        self.assertEqual(result["omitted"][CASE], (1., 1.))
        self.assertEqual(result["omitted"][second], (2., 2.))
        results[second, "pardiso"] = ("timeout", None)
        single = audit.cold_sensitivity(results, "complex")
        self.assertEqual(single["omitted"], {})
        self.assertEqual(single["rounds"], [(2., 2.)] * 3)

    def test_residual_screen_is_symmetric_and_does_not_change_primary_pairs(self):
        results = {(CASE, solver): ("gold", samples(solver)[1:])
                   for solver in ("current", "pardiso")}
        peaks = {key: 1e-6 for key in results}
        args = results, "complex", "current", "pardiso"
        self.assertEqual(audit.rhs_screen(*args, peaks), {"Chevron1"})
        for key in peaks:
            self.assertFalse(audit.rhs_screen(*args, {**peaks, key: 1.01e-6}))
        self.assertEqual(audit.summarize(*args)["pairs"], 1)

    def test_suite_order_and_input_digest(self):
        rows = sorted([r for solver in audit.solvers(CASE, False) for r in samples(solver)],
                      key=lambda r: (r["repeat"], r["order"]))
        for r in rows:
            if r["solver"] == "current_fp32":
                r.update(precision_used="fp64_fallback", precision_factor="fp32")
        with tempfile.TemporaryDirectory() as tmp, patch.object(audit, "CASES", {CASE: "complex"}), \
                patch.object(audit, "metadata", return_value={}):
            peaks = {}

            def load():
                with (Path(tmp) / "results_alpha_xeon.csv").open("w", newline="") as out:
                    writer = csv.DictWriter(out, fieldnames=audit.COLD_FIELDS, extrasaction="ignore")
                    writer.writeheader()
                    writer.writerows(rows)
                return audit.read_suite(Path(tmp), "xeon", False, rhs_peaks=peaks)

            rows[0]["rel_res"] = 0.125
            self.assertEqual(load()[-1], {})
            self.assertEqual(peaks[CASE, "current"], 0.125)
            rows[1], rows[2] = rows[2], rows[1]
            with self.assertRaisesRegex(ValueError, "CSV row order"):
                load()
            rows[0]["mtx_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "input checksum"):
                load()


if __name__ == "__main__":
    unittest.main()
