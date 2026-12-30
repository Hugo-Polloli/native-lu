"""Audit the supplementary Windows runs, independent of the cloud scorecards."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re

from audit_alpha import (CASES, CIRCUITS, COLD_FIELDS, HASHES, HERE, IPARM, REUSE_FIELDS,
                         audit_series, check, check_complex, check_mkl, csv_rows, summarize)

SCHEDULE = ["current", "current_fp32", "pardiso", "measured_fp32", "measured", "superlu"]
KLU_FILES = {"klu_probe.dll", "libklu.dll", "libamd.dll", "libbtf.dll", "libcolamd.dll",
             "libsuitesparseconfig.dll"}
COLD = "results_alpha_ryzen.csv"
META = "bench_env_alpha_ryzen.json"
MEASURED = "fd8049d807b218a770ef5f56d2586c1d36b225ce"


CIRCUIT_CASES = [k for k in CASES if k.split("/")[-1] in CIRCUITS]
CIRCUIT_SOLVERS = ["current_1t", "klu", "measured_1t"]


def files(circuits):
    if circuits:
        return "results_circuits_ryzen.csv", "bench_env_circuits_ryzen.json"
    return COLD, META


def read_part(parts, case, circuits):
    """Match the lock receipt to the exact invocation before stripping local paths."""
    name = case.split("/")[-1]
    data = json.loads((parts / f"{name}.json").read_text())
    check(data["id"] == case, case, "wrong case")
    receipt = json.loads((parts / f"{name}.lock.json").read_text())
    check(receipt["owner"] == "lab-native-lu-moonshot" and receipt["quiet_verified"] is True
          and receipt["pinned_physical_8c"] is True and receipt["exit_code"] == 0
          and not receipt["high_priority"], case, "quiet guard")
    cmd = receipt["command"]

    def argument(flag):
        check(cmd.count(flag) == 1 and cmd.index(flag) + 1 < len(cmd), case, "missing argument", flag)
        return cmd[cmd.index(flag) + 1]

    builds = data["env"]["builds"]
    series = "run-group" in cmd
    if series:
        members = argument("run-group").split(",")
        panel = CIRCUIT_CASES if circuits else CASES
        check(1 <= len(members) <= 4 and len(members) == len(set(members))
              and all(c in panel for c in members) and case in members
              and "run" not in cmd and "--case" not in cmd, case, "incorrect benchmark group")
    else:
        check(argument("--case" if "--case" in cmd else "run") == case, case, "incorrect case")
    check(argument("--revision") == builds["current"]["revision"]
          and Path(argument("--output")).resolve() == parts.resolve()
          and ("--klu-probe" in cmd) == circuits, case, "incorrect benchmark receipt")
    for label, flag in [("current", "--library"), ("measured", "--measured-library")]:
        path = Path(argument(flag))
        check(path.is_file() and path.suffix == ".dll", case, "missing library", label)
        with path.open("rb") as f:
            check(hashlib.file_digest(f, "sha256").hexdigest() == builds[label]["sha256"],
                  case, label, "DLL digest")
        receipt_data = json.loads(path.with_suffix(".build.json").read_text())
        check(receipt_data == {k: v for k, v in builds[label].items() if k not in ("version", "simd")},
              case, label, "build record")
    if circuits:
        probe = Path(argument("--klu-probe")).resolve(strict=True)
        hashes = data["env"]["klu_dlls"]
        check(probe.name == "klu_probe.dll" and set(hashes) == KLU_FILES, case, "KLU adapter")
        for filename, digest in hashes.items():
            check(hashlib.sha256(probe.with_name(filename).read_bytes()).hexdigest() == digest,
                  case, filename, "KLU DLL digest")
    # cpu_lock reports local time rounded down to seconds after sampling
    # the host a second time. Measure durations inside that outer interval.
    stamped = datetime.fromisoformat(receipt["timestamp"])
    if stamped.tzinfo is None:
        local = timezone(timedelta(minutes=data["host"]["utc_offset_min"]))
        stamped = stamped.replace(tzinfo=local)
    stamped = stamped.astimezone(timezone.utc)
    host = dict(data["host"], quiet=receipt["env_before"], after=receipt["env_after"],
                receipt_utc=stamped.isoformat(), wall_s=receipt["wall_s"])
    if series:
        sample = json.loads((parts / f"{name}.quiet.json").read_text())
        check(sample["case"] == case and sample["members"] == members, case, "incorrect group sample")
        host.update(group=members, case_quiet=sample["quiet"], checked_at=sample["timestamp"])
    check_host(case, host, circuits)
    with (parts / f"{name}.csv").open(newline="") as stream:
        rows = list(csv_rows(stream, circuits))
    check(all(r["id"] == case for r in rows), case, "wrong observation")
    return data["env"], host, rows


def check_host(case, host, circuits):
    def check_quiet(q):
        check(0 <= q["cpu_pct"] <= 18 and q["rustc_count"] == q["cargo_count"] == 0
              and q["ram_free_gb"] >= 12, case, "quiet-host check")

    check_quiet(host["quiet"])
    after = host["after"]
    check(0 <= after["cpu_pct"] <= 100 and min(after["rustc_count"], after["cargo_count"]) >= 0
          and after["ram_free_gb"] > 0, case, "missing final host telemetry")
    load = host["logical_cpu_pct"]
    check(len(load) == 16 and all(0 <= v <= 100 for v in load)
          and min(host["free_before"], host["free_after"]) > 0, case, "system load")
    start, end, stamped = (datetime.fromisoformat(host[k]) for k in ("start", "end", "receipt_utc"))
    workers = datetime.fromisoformat(host["workers_started"])
    check(all(t.utcoffset() == timedelta(0) for t in (start, workers, end, stamped))
          and start <= workers < end and -840 <= host["utc_offset_min"] <= 840
          and start < end and 0 < (end - start).total_seconds() <= host["wall_s"] + 0.001
          and -1 < (stamped - end).total_seconds()
          and (stamped - start).total_seconds() <= host["wall_s"] + 30,
          case, "observation interval")
    if "group" in host:
        members = host["group"]
        panel = CIRCUIT_CASES if circuits else CASES
        check(1 <= len(members) <= 4 and len(members) == len(set(members))
              and all(c in panel for c in members) and case in members, case, "group membership")
        check_quiet(host["case_quiet"])
        checked = datetime.fromisoformat(host["checked_at"])
        check(checked.utcoffset() == timedelta(0) and 0 <= (start - checked).total_seconds() <= 180
              and (stamped - checked).total_seconds() <= host["wall_s"] + 30,
              case, "case check outside lock")
    if not circuits:
        check_mkl(host["mkl_smoke"], 2)
    return start, end


def background_load(host, circuits):
    # Report every observation. An additional sensitivity subset omits
    # busy siblings and sustained background load by a predeclared rule.
    cpus = [8] if circuits else [8, 10]
    load = host["logical_cpu_pct"]
    background = [v for i, v in enumerate(load) if i not in cpus]
    return (any(load[i + 1] > 18 for i in cpus) or sum(background) > 18 * len(background)
            or any(host["after"][k] for k in ("rustc_count", "cargo_count")))


def assemble(parts, root, *, circuits=False):
    """Join one quiet-host observation per matrix, without copying local paths."""
    cold, meta = files(circuits)
    env = None
    samples, rows = {}, []
    for case in (CIRCUIT_CASES if circuits else CASES):
        new_env, host, part = read_part(parts, case, circuits)
        env = env or new_env
        check(new_env == env, case, "inconsistent run")
        samples[case] = host
        rows.extend(part)
    with (root / cold).open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=REUSE_FIELDS if circuits else COLD_FIELDS,
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (root / meta).open("x", newline="\n") as f:
        json.dump(dict(env=env, cases=samples), f, indent=2)
        f.write("\n")


def audit(root=HERE, *, circuits=False):
    cold, meta = files(circuits)
    data = json.loads((root / meta).read_text())
    e = data["env"]
    cases = CIRCUIT_CASES if circuits else CASES
    schedule = CIRCUIT_SOLVERS if circuits else SCHEDULE
    cpus = [8] if circuits else [8, 10]
    timeout = 60 if circuits else 120
    check("9800X3D" in e["cpu"] and e["cpus"] == cpus and "Windows" in e["os"], "host")
    mask = sum(1 << c for c in cpus)
    check(e["core_masks"] == [3 << (2 * i) for i in range(8)]
          and sum(bool(c & mask) for c in e["core_masks"]) == len(cpus), "physical cores")
    if circuits:
        check(e["klu"] == [2, 3, 5] and e["update"] == "two_outer_products_v1"
              and set(e["klu_dlls"]) == KLU_FILES
              and all(re.fullmatch(r"[a-f0-9]{64}", v) for v in e["klu_dlls"].values()), "KLU")
    else:
        check("2026.3" in e["mkl"] and {int(k): v for k, v in e["iparm"].items()} == IPARM
              and set(e["mkl_dlls"]) == {"mkl_rt.3.dll", "libiomp5md.dll"}
              and all(re.fullmatch(r"[a-f0-9]{64}", v) for v in e["mkl_dlls"].values()), "oneMKL")
    check(e["timeout_s"] == timeout and e["repeats"] == 3 and e["solvers"] == schedule, "protocol")
    nt = str(len(cpus))
    check(e["variables"] == dict(MKL_NUM_THREADS=nt, OMP_NUM_THREADS=nt, OPENBLAS_NUM_THREADS="1",
          KMP_DUPLICATE_LIB_OK="FALSE",
          MKL_DYNAMIC="FALSE", KMP_AFFINITY="none", OMP_WAIT_POLICY="PASSIVE", NATIVE_LU_THREADS=nt,
          MKL_VERBOSE="0", NLU_PROBE="", MKL_INTERFACE_LAYER="LP64", MKL_THREADING_LAYER="INTEL"),
          "worker environment")
    builds = e["builds"]
    check(set(builds) == {"current", "measured"} and builds["measured"]["revision"] == MEASURED,
          "source versions")
    check(builds["current"]["revision"] != MEASURED, "same revision")
    check(len({b["sha256"] for b in builds.values()}) == 2, "same library")
    check(len({b["source_sha256"] for b in builds.values()}) == 2, "same source")
    peer = root / files(not circuits)[1]
    if peer.exists():
        check(json.loads(peer.read_text())["env"]["builds"] == builds, "different local builds")
    for key in ("rustc", "cargo"):
        check(builds["measured"][key] == builds["current"][key]
              and "x86_64-pc-windows-msvc" in builds["current"][key], "toolchain", key)
    for label, b in builds.items():
        expected = "1.3.0-alpha.2" if label == "current" else "1.3.0-alpha.1"
        check(b["version"] == expected and b["simd"] == 2
              and b["rustflags"] == "-D warnings"
              and b["command"] == ["cargo", "build", "--release", "--lib", "--offline", "--locked", "-j", "2"]
              and re.fullmatch(r"[a-f0-9]{64}", b["sha256"])
              and re.fullmatch(r"[a-f0-9]{64}", b["source_sha256"])
              and re.fullmatch(r"[a-f0-9]{40}", b["revision"]), b, "build")
    check(set(data["cases"]) == set(cases), "metadata coverage")
    intervals, busy = [], set()
    for case, host in data["cases"].items():
        intervals.append(check_host(case, host, circuits))
        if background_load(host, circuits):
            busy.add(case)
    intervals.sort()
    check(all(x[1] <= y[0] for x, y in zip(intervals, intervals[1:])), "concurrent cases")

    groups = defaultdict(list)
    inputs, results, errors = {}, {}, {}
    sequence = {name: index for index, name in enumerate(CASES)}
    previous = (-1, -1, -1)
    with (root / cold).open(newline="") as stream:
        for r in csv_rows(stream, circuits):
            name, solver = r["id"], r["solver"]
            check(name in cases and solver in schedule and r["mtx_sha256"] == HASHES[name], name, solver, "input")
            position = (sequence[name], int(r["repeat"]), int(r["order"]))
            check(position > previous, name, solver, "row order")
            previous = position
            dims = (int(r["n"]), int(r["nnz"]), int(r["structural_rank"]))
            check(dims[0] > 0 and dims[1] > 0 and 0 <= dims[2] <= dims[0]
                  and inputs.setdefault(name, dims) == dims, name, "shape")
            groups[name, solver].append(r)
    for case in cases:
        for solver in schedule:
            records = groups.pop((case, solver), [])
            status, series = audit_series(records, case, solver, circuits,
                                          schedule=schedule, uniform_budget=timeout, rotation=1 if circuits else 2)
            if series is not None and inputs[case][2] < inputs[case][0]:
                status, series = "residual_only", None
            results[case, solver] = status, series
            if status != "gold":
                errors[case, solver] = status, records[-1]["reason"]
    expected = set() if circuits else {"Bai/dwg961a"}
    check(not groups and {k for k, (n, _, rank) in inputs.items() if rank < n} == expected,
          "unexpected structural failures")
    if not circuits:
        check_complex("ryzen", inputs, results, errors)
    if busy:
        print("Additional background load on", *sorted(busy))
        report({k: v for k, v in results.items() if k[0] not in busy}, circuits=circuits,
               label="lower-load subset")
    return e, results


def report(results, *, circuits=False, label="all observations"):
    print(label)
    if circuits:
        for reference in ("measured_1t", "klu"):
            for k in ("analyze_ms", "numeric_ms", "refactor_ms", "initial_solve_ms", "solve_ms"):
                q = summarize(results, "real", "current_1t", reference, k)
                if q:
                    print("circuits", reference, k, {k: v for k, v in q.items() if k != "samples"})
        return
    for kind in ("complex", "real"):
        for solver in SCHEDULE:
            statuses = Counter(v[0] for (case, s), v in results.items() if CASES[case] == kind and s == solver)
            print(kind, solver, dict(statuses))
        for candidate, reference in [("current", ref) for ref in ("measured", "pardiso", "superlu")] + [
            ("current_fp32", "measured_fp32"), ("current_fp32", "current")
        ]:
            q = summarize(results, kind, candidate, reference)
            if q:
                print(kind, candidate, "vs", reference, {k: v for k, v in q.items() if k != "samples"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assemble", type=Path)
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--circuits", action="store_true")
    args = parser.parse_args()
    if args.assemble:
        assemble(args.assemble, args.root, circuits=args.circuits)
    report(audit(args.root, circuits=args.circuits)[1], circuits=args.circuits)
