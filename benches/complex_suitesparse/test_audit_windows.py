"""Synthetic checks of the Windows pairing, independent of Julia, MKL and SciPy."""
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import audit_windows as audit
from test_audit_alpha import samples
import windows_pair as driver


def fixture(circuits, root):
    cpus = [8] if circuits else [8, 10]
    schedule = audit.CIRCUIT_SOLVERS if circuits else audit.SCHEDULE
    builds = {}
    paths = {}
    for key, revision in (("current", "a" * 40), ("measured", audit.MEASURED)):
        path = root / (key + ".dll")
        path.write_bytes(key.encode())
        paths[key] = str(path)
        receipt = dict(revision=revision, rustc="rustc x86_64-pc-windows-msvc",
                       cargo="cargo x86_64-pc-windows-msvc", rustflags="-D warnings",
                       command=["cargo", "build", "--release", "--lib", "--offline", "--locked", "-j", "2"],
                       source_sha256=hashlib.sha256(revision.encode()).hexdigest(),
                       sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        path.with_suffix(".build.json").write_text(json.dumps(receipt))
        builds[key] = dict(receipt, version="1.3.0-alpha.2" if key == "current" else "1.3.0-alpha.1", simd=2)
    env = dict(cpu="AMD Ryzen 7 9800X3D", os="Windows", core_masks=[3 << (2*i) for i in range(8)],
               cpus=cpus, builds=builds, solvers=schedule, variables=driver.limits(cpus),
               timeout_s=60 if circuits else 120, repeats=3)
    if circuits:
        for name in audit.KLU_FILES:
            (root / name).write_bytes(name.encode())
        env.update(klu=[2, 3, 5], update="two_outer_products_v1",
                   klu_dlls={f: hashlib.sha256(f.encode()).hexdigest() for f in audit.KLU_FILES})
    else:
        env.update(mkl="Intel 2026.3", iparm=audit.IPARM,
                   mkl_dlls={"mkl_rt.3.dll": "3" * 64, "libiomp5md.dll": "5" * 64})
    return env, paths


def part(root, case, circuits, i, env, paths):
    name = case.split("/")[-1]
    stamp = datetime(2026, 12, 30, tzinfo=timezone.utc) + timedelta(seconds=i * 10)
    host = dict(start=stamp.isoformat(), end=(stamp + timedelta(seconds=2)).isoformat(),
                workers_started=(stamp + timedelta(seconds=1)).isoformat(), utc_offset_min=60,
                logical_cpu_pct=[0.] * 16, free_before=2**34, free_after=2**34)
    if not circuits:
        host["mkl_smoke"] = ("2026.3 lp64 intel_thread Dyn:0 NThr:2 "
                             "mtype=13 phases=11,22,33,-1 iparm[26]=1 passed")
    (root / f"{name}.json").write_text(json.dumps(dict(id=case, env=env, host=host)))
    command = ["python", "wrapper", "run", case, "--revision", "a" * 40, "--library", paths["current"],
               "--measured-library", paths["measured"], "--output", str(root)]
    if circuits:
        command.extend(["--klu-probe", str(root / "klu_probe.dll")])
    quiet = dict(cpu_pct=4., rustc_count=0, cargo_count=0, ram_free_gb=24.)
    local = (stamp + timedelta(hours=1, seconds=5)).replace(tzinfo=None)
    lock = dict(owner="lab-native-lu-moonshot", quiet_verified=True, exit_code=0, high_priority=False,
                pinned_physical_8c=True, command=command, timestamp=local.isoformat(),
                wall_s=4., env_before=quiet, env_after=quiet)
    (root / f"{name}.lock.json").write_text(json.dumps(lock))
    schedule = env["solvers"]
    with (root / f"{name}.csv").open("w", newline="") as out:
        fields = audit.REUSE_FIELDS if circuits else audit.COLD_FIELDS
        writer = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for j in range(4):
            first = (j if circuits else 2 * j) % len(schedule)
            for k, solver in enumerate(schedule[first:] + schedule[:first]):
                row = samples(reuse=circuits)[j]
                row.update(id=case, mtx_sha256=audit.HASHES[case], solver=solver, order=k)
                if circuits:
                    row.update(solve8_ms="", separate8_ms="")
                if solver.endswith("_fp32"):
                    row.update(precision_used="fp32", precision_factor="fp32")
                if case == "Bai/dwg961a":
                    row.update(n=961, structural_rank=705)
                    if solver.startswith(("current", "measured")):
                        if j:
                            continue
                        row.update(status="error", reason="RuntimeError NativeLuStructurallySingularError rank")
                writer.writerow(row)


class WindowsAuditTest(unittest.TestCase):
    def test_receipt_host_and_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env, paths = fixture(False, root)
            case = "IBM_EDA/dc1"
            part(root, case, False, 0, env, paths)
            path = root / "dc1.lock.json"
            original = path.read_text()
            _, host, _ = audit.read_part(root, case, False)
            for key, value in (("pinned_physical_8c", False), ("timestamp", "2020-01-01T10:00:00"),
                               ("wall_s", 1.), ("command", ["run", "IBM_EDA/trans4"])):
                path.write_text(json.dumps({**json.loads(original), key: value}))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    audit.read_part(root, case, False)
            path.write_text(original)
            Path(paths["current"]).write_bytes(b"replacement")
            with self.assertRaisesRegex(ValueError, "DLL digest"):
                audit.read_part(root, case, False)
            for key, value in (("cpu_pct", -1.), ("cpu_pct", 20.), ("ram_free_gb", 10.),
                               ("rustc_count", 1), ("cargo_count", 1)):
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "quiet-host"):
                    audit.check_host(case, dict(host, quiet={**host["quiet"], key: value}), False)
            with self.assertRaisesRegex(ValueError, "thread count"):
                audit.check_host(case, dict(host, mkl_smoke=host["mkl_smoke"].replace("NThr:2", "NThr:20")), False)
            self.assertFalse(audit.background_load(host, False))
            for core in (9, 11):
                host["logical_cpu_pct"][core] = 100.
                self.assertTrue(audit.background_load(host, False))
                host["logical_cpu_pct"][core] = 0.

    def test_group_lock_requires_a_fresh_quiet_check_for_each_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env, paths = fixture(False, root)
            case = "IBM_EDA/dc1"
            part(root, case, False, 0, env, paths)
            path = root / "dc1.lock.json"
            receipt = json.loads(path.read_text())
            members = [case, "IBM_EDA/trans4"]
            receipt["command"][2:4] = ["run-group", ",".join(members)]
            path.write_text(json.dumps(receipt))
            probe = root / "dc1.quiet.json"
            sample = dict(case=case, members=members, timestamp="2026-12-29T23:59:59+00:00",
                          quiet=receipt["env_before"])
            probe.write_text(json.dumps(sample))
            _, observed, _ = audit.read_part(root, case, False)
            self.assertEqual(observed["group"], members)
            for change in (dict(case=members[1]), dict(members=members[::-1]),
                           dict(timestamp="2026-12-29T23:50:00+00:00"),
                           dict(quiet={**sample["quiet"], "cpu_pct": 22.})):
                probe.write_text(json.dumps({**sample, **change}))
                with self.subTest(change=change), self.assertRaises(ValueError):
                    audit.read_part(root, case, False)
            for series in (members[1:], [case, case], [case, "no/such-input"]):
                receipt["command"][3] = ",".join(series)
                path.write_text(json.dumps(receipt))
                with self.subTest(series=series), self.assertRaisesRegex(ValueError, "benchmark group"):
                    audit.read_part(root, case, False)

    def test_assemble_both_schedules_and_reject_overlap(self):
        for circuits in (False, True):
            with self.subTest(circuits=circuits), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                env, paths = fixture(circuits, root)
                cases = audit.CIRCUIT_CASES if circuits else audit.CASES
                for i, case in enumerate(cases):
                    part(root, case, circuits, i, env, paths)
                audit.assemble(root, root, circuits=circuits)
                results = audit.audit(root, circuits=circuits)[1]
                self.assertEqual(len(results), len(cases) * len(env["solvers"]))
                if not circuits:
                    self.assertEqual(results["Bai/dwg961a", "pardiso"], ("residual_only", None))
                metadata = root / audit.files(circuits)[1]
                data = json.loads(metadata.read_text())
                first, second = list(data["cases"])[:2]
                data["cases"][second] = data["cases"][first]
                metadata.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, "concurrent cases"):
                    audit.audit(root, circuits=circuits)
                data["env"]["builds"]["current"]["revision"] = audit.MEASURED
                metadata.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, "same revision"):
                    audit.audit(root, circuits=circuits)

    def test_toolchain_and_klu_dependencies_match_the_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env, paths = fixture(True, root)
            case = "IBM_EDA/dc1"
            part(root, case, True, 0, env, paths)
            audit.read_part(root, case, True)
            receipt = root / "current.build.json"
            original = receipt.read_text()
            receipt.write_text(json.dumps({**json.loads(original), "rustflags": "-C target-cpu=native"}))
            with self.assertRaisesRegex(ValueError, "build record"):
                audit.read_part(root, case, True)
            receipt.write_text(original)
            (root / "libamd.dll").write_bytes(b"replacement")
            with self.assertRaisesRegex(ValueError, "KLU DLL digest"):
                audit.read_part(root, case, True)

    def test_timed_slots_match_for_comparable_pairs(self):
        self.assertEqual(driver.SOLVERS, audit.SCHEDULE)
        slots = {name: sorted((i - 2 * j) % 6 for j in (1, 2, 3))
                 for i, name in enumerate(driver.SOLVERS)}
        for name in ("current", "pardiso", "measured"):
            self.assertEqual(slots[name], [0, 2, 4])
        for name in ("current_fp32", "measured_fp32", "superlu"):
            self.assertEqual(slots[name], [1, 3, 5])
        with self.assertRaisesRegex(ValueError, "complete git commit"):
            driver.archive("HEAD", Path("."))

    def test_worker_checks_bracket_each_observation(self):
        cpu = [8, 10]
        process = SimpleNamespace(cpu_affinity=lambda: cpu)
        mkl = SimpleNamespace(MKL_Get_Max_Threads=lambda: 2, MKL_Get_Dynamic=lambda: 0)
        pipe = []
        conn = SimpleNamespace(send=pipe.append, recv=lambda: None)

        def worker(pipe, *_args, load_mkl, **_kw):
            runtime = load_mkl()
            pipe.send("ready")
            cpu.pop()
            pipe.send({"sample": 1})
            cpu.append(10)
            runtime.MKL_Get_Dynamic = lambda: 1
            pipe.send({"sample": 2})

        stubs = {"psutil": SimpleNamespace(Process=lambda: process), "run": SimpleNamespace()}
        with patch.dict(sys.modules, stubs), patch.dict(os.environ, driver.limits(cpu), clear=True), \
                patch.object(driver, "runtime", return_value=mkl):
            with patch.dict(os.environ, KMP_DUPLICATE_LIB_OK="True"):
                driver.setup({}, worker, conn, "pardiso", None, None, None)
            self.assertEqual(pipe, ["worker did not inherit thread limits"])
            pipe.clear()
            driver.setup({}, worker, conn, "pardiso", None, None, None)
        self.assertEqual(pipe, ["ready", "worker affinity changed", "PARDISO thread limit changed"])


if __name__ == "__main__":
    unittest.main()
