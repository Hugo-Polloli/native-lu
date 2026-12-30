"""Audit the alpha cold and reuse runs from their raw, per-trial CSVs.

Only the Python standard library is needed. The earlier released benchmark
has its own audit.py and a different set of solvers and inputs.
"""
from collections import Counter, defaultdict
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import re
import statistics
import sys

HERE = Path(__file__).resolve().parent
CASES = {f"{group}/{name}": kind for file in ("manifest.json", "challenges.json")
         for kind, group, name in json.loads((HERE / file).read_text())}
HASHES = json.loads((HERE / "matrix_hashes.json").read_text())
CIRCUITS = {"circuit_3", "circuit_4", "memplus", "dc1", "trans4", "scircuit", "rajat24", "rajat29"}
REAL_AGAIN = CIRCUITS | {"2D_27628_bjtcai", "3D_28984_Tetra", "mosfet2", "2D_54019_highK",
                         "pre2", "tmt_unsym", "3D_51448_3D", "FEM_3D_thermal2", "matrix-new_3", "para-5"}
COMPLEX_AGAIN = {"qc2534", "waveguide3D", "light_in_tissue", "Chevron1", "Chevron2",
                 "Chevron3", "kim1", "fem_filter", "vfem"}
IPARM = {0: 1, 1: 3, 7: 2, 9: 13, 10: 1, 11: 0, 12: 1, 26: 0, 27: 0, 34: 1, 59: 0}
TIMEOUT = 60
VERSION_TIMEOUT = 120
GOLD = 1e-10
HOSTS = {"xeon": ("c4-standard-16", "8581C"), "epyc": ("c4d-standard-16", "EPYC 9B45")}


def check(condition, *message):
    if not condition:
        raise ValueError(" ".join(map(str, message)))


# The writer imports numerical packages. Keep a separate, standard-library
# description of the archived CSV schemas so a driver change is detectable.
COLD_FIELDS = ["id", "n", "nnz", "mtx_sha256", "solver", "status", "reason",
          "repeat", "order", "factor_ms", "solve_ms", "total_ms", "eta", "ir_steps",
          "analyze_ms", "numeric_ms", "ordering_used", "num_supernodes", "nnz_l", "nnz_u",
          "flops_factor", "delayed_pivots", "tiny_pivots", "mkl_nnz", "mkl_mflops",
          "precision_used", "precision_factor", "elapsed_s", "rel_res", "x_inf",
          "structural_rank", "mkl_perturbed", "superlu_nnz"]
REUSE_FIELDS = ["id", "n", "nnz", "mtx_sha256", "solver", "status", "reason",
          "repeat", "order", "elapsed_s", "analyze_ms", "numeric_ms", "refactor_ms",
          "solve_ms", "solve8_ms", "separate8_ms", "eta", "eta8", "eta_separate",
          "precision_used", "ir_steps", "precision_factor", "precision_initial",
          "precision_refactor", "precision8", "precision_separate", "block_first",
          "initial_solve_ms", "mkl_perturbed", "structural_rank", "eta_initial",
          "ir_steps_initial", "mkl_perturbed_initial", "ir_steps8",
          "x_inf", "x_inf_initial", "x_inf8", "x_inf_separate",
          "rel_res", "rel_res_initial", "rel_res8", "rel_res_separate"]


def csv_rows(stream, reuse):
    reader = csv.DictReader(stream)
    check(reader.fieldnames == (REUSE_FIELDS if reuse else COLD_FIELDS), "unexpected CSV header")
    for record in reader:
        check(None not in record and None not in record.values(), "truncated or overlong CSV row")
        yield record


def check_mkl(smoke, threads):
    for token in ("2026.3", "lp64", "intel_thread", "Dyn:0",
                  "mtype=13 phases=11,22,33,-1 iparm[26]=1 passed"):
        check(token in smoke, "oneMKL smoke check failed", token)
    check(re.search(rf"\bNThr:{threads}\b", smoke), "unexpected thread count", threads)


def expected_rejection(case, solver, message):
    # A worker exit, loader failure or allocation failure is a broken
    # measurement. It must not be discarded as an unmatched solve.
    if message == "RuntimeError ValueError invalid error denominator":
        return True
    match = re.fullmatch(r"RuntimeError ValueError backward error (\S+), relative residual (\S+), "
                         r"\|x\| (\S+)", message)
    if match:
        eta, relative, _ = map(float, match.groups())
        return eta > GOLD or not (math.isfinite(eta) and math.isfinite(relative))
    if case != "Bai/dwg961a":
        return False
    if solver == "superlu":
        return message == "RuntimeError RuntimeError Factor is exactly singular"
    return (solver.startswith(("current", "baseline", "measured"))
            and message.startswith("RuntimeError NativeLuStructurallySingularError "))


def solvers(case, reuse):
    """This independent schedule also checks omissions and unplanned additions."""
    name = case.split("/")[-1]
    if reuse and name not in REAL_AGAIN | COMPLEX_AGAIN:
        return []
    order = ["current", "pardiso", "baseline"]
    if not reuse:
        order.append("superlu")
    order.append("current_fp32")
    if CASES[case] == "real":
        order.append("baseline_fp32")
    order.append("pardiso_noir")
    if reuse and name in CIRCUITS:
        order.extend(["klu", "current_1t", "baseline_1t"])
    return order


def metadata(path, arch, reuse, *, confirm=False):
    env = json.loads(path.read_text())
    machine, model = HOSTS[arch]
    check(env["machine"] == machine and model in env["cpu"], path, "unexpected host")
    check(len(set(env["affinity"])) == len(env["affinity"]) == 8, path, "affinity")
    topology = env["cpu_socket_core"]
    check([item[0] for item in topology] == sorted(env["affinity"])
          and all(len(item) == 3 and all(isinstance(v, int) and v >= 0 for v in item) for item in topology)
          and len({(socket, core) for _, socket, core in topology}) == 8,
          path, "eight distinct physical cores required")
    builds = env["binaries"]
    required = {"current"} if confirm else {"current", "baseline", "baseline_fp32"}
    check(set(builds) == required, path, "binary list")
    for label, item in builds.items():
        check(item["version"] == (env["native_lu"] if label == "current" else "1.3.0")
              and item["simd"] == 2 and re.fullmatch(r"[a-f0-9]{64}", item["sha256"]),
              path, label, "version, SIMD or library digest")
    check(len({item["sha256"] for item in builds.values()}) == len(required),
          path, "duplicate native binary")
    check(env["mtype"] == 13 and (confirm or env["mtype_real"] == 11), path, "PARDISO matrix type")
    check({int(k): v for k, v in env["iparm"].items()} == IPARM, path, "iparm")
    if confirm:
        check(not reuse and env["solvers"] == ["current", "pardiso"], path, "confirmation schedule")
        check(env["mkl_layers"] == ["LP64", "INTEL"] and env["profiling"] is False,
              path, "confirmation environment")
        check(not {"baseline", "baseline_fp32", "pardiso_noir_iparm", "mtype_real"} & env.keys(),
              path, "unexpected solver")
    else:
        check({int(k): v for k, v in env["pardiso_noir_iparm"].items()} == {**IPARM, 7: 0},
              path, "pardiso_noir_iparm")
    check_mkl(env["mkl_smoke"], 8)
    check(env["repeats"] == 3 and env["timeout_s"] == TIMEOUT and env["gold"] == GOLD and
          env["version_timeout_s"] == (TIMEOUT if confirm else VERSION_TIMEOUT), path, "protocol")
    check(env["native_lu"] in ("1.3.0-alpha.1", "1.3.0-alpha.2"), path, "versions")
    if not confirm:
        check(env["baseline"] == "a0e182e" and env["baseline_fp32"] == "a0e182e without MXCSR guard",
              path, "versions")
    check(re.fullmatch(r"[a-f0-9]{64}", env["source_sha256"]), path, "source digest")
    check(datetime.fromisoformat(env["finish_utc"]) > datetime.fromisoformat(env["start_utc"]),
          path, "incomplete run")
    check(env["variables"] == dict(RUSTFLAGS="-C target-cpu=native -D warnings", MKL_NUM_THREADS="8",
          OMP_NUM_THREADS="8", OPENBLAS_NUM_THREADS="1", MKL_DYNAMIC="FALSE", MKL_VERBOSE="0",
          OMP_WAIT_POLICY="PASSIVE"), path, "environment")
    if reuse:
        check("libklu2" in env["klu"] and re.fullmatch(r"[a-f0-9]{64}", env["klu_sha256"]),
              path, "KLU missing")
        check(env["single_cpu"] == min(env["affinity"]), path, "single-core pinning")
        check(env["update"] == "two_outer_products_v1", path, "value update")
    return env


def number(r, field, positive=False):
    v = float(r[field])
    check(math.isfinite(v) and (v > 0 if positive else v >= 0), r["id"], r["solver"], field, v)
    return v


def validate_sample(r, reuse):
    case, solver = r["id"], r["solver"]
    block = reuse and CASES[case] == "complex"
    suffixes = [""] + (["_initial"] if reuse else []) + (["8", "_separate"] if block else [])
    for s in suffixes:
        check(number(r, "eta" + s) <= GOLD, case, solver, "error threshold", s)
        number(r, "x_inf" + s, True)
        number(r, "rel_res" + s)
    timings = ["solve_ms"]
    if solver != "superlu":
        timings.extend(["analyze_ms", "numeric_ms"])
    if reuse:
        timings.extend(["initial_solve_ms", "refactor_ms"])
        if block:
            timings.extend(["solve8_ms", "separate8_ms"])
            check(int(r["block_first"]) == int((int(r["repeat"]) + int(r["n"])) % 2 == 0),
                  case, solver, "block timing order")
        else:
            check(not r["solve8_ms"] and not r["separate8_ms"], case, solver, "unexpected batch")
    else:
        timings.extend(["factor_ms", "total_ms"])
        check(math.isclose(float(r["total_ms"]), float(r["factor_ms"]) + float(r["solve_ms"])),
              case, solver, "total")
        if solver != "superlu":
            check(math.isclose(float(r["factor_ms"]), float(r["analyze_ms"]) + float(r["numeric_ms"])),
                  case, solver, "factor phases")
    for k in timings:
        number(r, k, True)
    if solver.startswith(("current", "measured")):
        fields = ["precision_factor", "precision_used"]
        if reuse:
            fields.extend(["precision_initial", "precision_refactor"])
        if block:
            fields.extend(["precision8", "precision_separate"])
        allowed = {"fp32", "fp64_fallback"} if solver.endswith("_fp32") else {"fp64"}
        check(all(r[k] in allowed for k in fields), case, solver, "actual precision")
    if solver not in {"superlu", "klu"}:
        check(number(r, "ir_steps").is_integer(), case, solver, "nonintegral iteration count")
    if solver.startswith("pardiso"):
        number(r, "mkl_perturbed")
        if reuse:
            number(r, "mkl_perturbed_initial")
    if reuse and solver != "klu":
        number(r, "ir_steps_initial")
        if block:
            number(r, "ir_steps8")


def audit_series(rows, case, solver, reuse, *, schedule=None, uniform_budget=None, rotation=1):
    """A missing repeat, a result after a failure, or a bad rotation is an error."""
    order = schedule if schedule is not None else solvers(case, reuse)
    position = order.index(solver)
    budget = VERSION_TIMEOUT if (
        not reuse and CASES[case] == "complex" and solver in ("current", "baseline")
    ) else TIMEOUT
    if uniform_budget is not None:
        budget = uniform_budget
    elapsed = 0.
    check(1 <= len(rows) <= 4, case, solver, "sample count", len(rows))
    for j, r in enumerate(rows):
        check(int(r["repeat"]) == j - 1 and int(r["order"]) == (position - j * rotation) % len(order),
              case, solver, "repetition or order", j)
        if r["status"] != "gold":
            check(j == len(rows) - 1 and r["status"] in {"error", "timeout"} and r["reason"],
                  case, solver, "invalid terminal row")
            if r["status"] == "error":
                check(expected_rejection(case, solver, r["reason"]),
                      case, solver, "unexpected worker failure", r["reason"])
            else:
                check(r["reason"] == f"{budget:g} s total", case, solver, "timeout reason")
            return r["status"], None
        check(not r["reason"], case, solver, "unexpected failure message")
        validate_sample(r, reuse)
        current = number(r, "elapsed_s", True)
        check(elapsed < current <= budget, case, solver, "cumulative budget")
        wall = sum(float(r[k]) for k in ("analyze_ms", "numeric_ms", "initial_solve_ms",
                   "refactor_ms", "solve_ms", "solve8_ms", "separate8_ms") if r.get(k)) if reuse else float(r["total_ms"])
        check(wall <= 1000 * (current - elapsed) + 0.01, case, solver, "timer inconsistent")
        elapsed = current
    check(len(rows) == 4, case, solver, "incomplete trial")
    return ("gold" if uniform_budget is not None or elapsed <= TIMEOUT else "over_60s"), rows[1:]


def read_suite(root, arch, reuse, *, rhs_peaks=None, confirm=False):
    suite = "confirm" if confirm else "reuse" if reuse else "alpha"
    env = metadata(root / f"bench_env_{suite}_{arch}.json", arch, reuse, confirm=confirm)
    schedule = {name: ["current", "pardiso"] if confirm else solvers(name, reuse)
                for name, kind in CASES.items() if not confirm or kind == "complex"}
    inputs, groups, results, errors = {}, defaultdict(list), {}, {}
    sequence = {name: index for index, name in enumerate(CASES)}
    previous = (-1, -1, -1)
    with (root / f"results_{suite}_{arch}.csv").open(newline="") as stream:
        for r in csv_rows(stream, reuse):
            name, solver = r["id"], r["solver"]
            check(name in schedule and solver in schedule[name], name, solver, r["reason"])
            position = (sequence[name], int(r["repeat"]), int(r["order"]))
            check(position > previous, name, solver, "unexpected CSV row order")
            previous = position
            check(r["mtx_sha256"] == HASHES[name], name, "input checksum")
            key = int(r["n"]), int(r["nnz"]), int(r["structural_rank"])
            check(key[1] > 0 and 0 <= key[2] <= key[0] and key[0] > 0
                  and inputs.setdefault(name, key) == key, name, "input dimensions or rank")
            groups[name, solver].append(r)
    for name, order in schedule.items():
        for solver in order:
            rows = groups.pop((name, solver), [])
            status, samples = audit_series(rows, name, solver, reuse, schedule=order,
                                           uniform_budget=TIMEOUT if confirm else None)
            if inputs[name][2] < inputs[name][0] and samples is not None:
                # Preserve raw residual passes in the CSV, separate them
                # from solves of full-rank inputs in every timing table.
                status, samples = "residual_only", None
            if status == "gold" and rhs_peaks is not None:
                # The robustness check includes the warmup and every solve,
                # even though only the three timed rounds enter the median.
                rhs_peaks[name, solver] = max(
                    float(v) for r in rows for k, v in r.items() if k.startswith("rel_res") and v
                )
            results[name, solver] = status, samples
            if status != "gold":
                errors[name, solver] = status, rows[-1]["reason"]
    check(not groups, "extra measurements")
    return env, inputs, results, errors


def rhs_screen(results, kind, candidate, reference, peaks, limit=1e-6):
    """Filter eligible pairs symmetrically by the worst RHS-relative residual."""
    eligible = set()
    for case, category in CASES.items():
        if category != kind:
            continue
        keys = (case, candidate), (case, reference)
        if all(results.get(key, ("absent", None))[0] == "gold" for key in keys):
            if all(peaks[key] <= limit for key in keys):
                eligible.add(case.split("/")[-1])
    return eligible


def summarize(results, kind, candidate, reference, metric="total_ms", *,
              extended=False, cases=None, reference_metric=None):
    """Ratios of per-matrix medians on the exact shared GOLD intersection."""
    reference_metric = reference_metric or metric
    check(not extended or (kind == "complex" and candidate == "current" and reference == "baseline"),
          "only native complex version comparisons allow the longer budget")
    pairs = []
    for case, category in CASES.items():
        if category != kind or (cases is not None and case.split("/")[-1] not in cases):
            continue
        def timing(solver, field):
            status, series = results.get((case, solver), ("absent", None))
            if series is None or (not extended and status != "gold"):
                return None
            if field in ("solve8_ms", "separate8_ms") and (
                any(r["precision8"] != r["precision_separate"] or
                    r["precision_used"] != r["precision8"] for r in series)
            ):
                # A switch of numeric factors during one of the two calls
                # is an end-to-end observation, not a pure block speedup.
                return None
            return statistics.median(float(r[field]) for r in series)

        a = timing(candidate, metric)
        b = timing(reference, reference_metric)
        if a is not None and b is not None:
            pairs.append((case, a, b))
    if not pairs:
        return None
    ratios = [b / a for _, a, b in pairs]
    ours = sum(a for _, a, _ in pairs)
    other = sum(b for _, _, b in pairs)
    return dict(pairs=len(pairs), wins=sum(q > 1 for q in ratios),
                geometric=statistics.geometric_mean(ratios), summed=other / ours,
                candidate_ms=ours, reference_ms=other, samples=pairs)


def cold_sensitivity(results, kind, candidate="current", reference="pardiso"):
    """Keep the original GOLD pairs fixed. No sample is reclassified."""
    sample = summarize(results, kind, candidate, reference)
    if not sample:
        return None

    def rates(pairs):
        return (statistics.geometric_mean(other / ours for _, ours, other in pairs),
                sum(other for _, _, other in pairs) / sum(ours for _, ours, _ in pairs))

    pairs = sample["samples"]
    rounds = []
    for j in range(3):
        def time(case, solver):
            return float(results[case, solver][1][j]["total_ms"])
        rounds.append(rates([(name, time(name, candidate), time(name, reference))
                             for name, _, _ in pairs]))
    omitted = {name: rates(pairs[:j] + pairs[j + 1:]) for j, (name, _, _) in enumerate(pairs)
               if len(pairs) > 1}
    return dict(rounds=rounds, omitted=omitted)


def report(results, reuse, rhs_peaks=None):
    counts = defaultdict(Counter)
    for (name, solver), (status, series) in results.items():
        counts[CASES[name], solver][status] += 1
    for (kind, solver), tallies in sorted(counts.items()):
        print(f"  {kind:7} {solver:14} {dict(tallies)}")

    def ratio(*args, subset="", **kwargs):
        sample = summarize(results, *args, **kwargs)
        if sample:
            label = " ".join(args)
            if kwargs.get("extended"):
                label += " version-only"
            if subset:
                label += " " + subset
            if "reference_metric" in kwargs:
                label += " vs " + kwargs["reference_metric"]
            print(f"  {label:55} {sample['wins']:2}/{sample['pairs']:<2}  "
                  f"GM {sample['geometric']:.4f}  sum {sample['summed']:.4f}  "
                  f"{sample['candidate_ms']:.3f} / {sample['reference_ms']:.3f} ms")

    for kind in ("complex", "real"):
        kept = set()
        paths = Counter()
        for (case, solver), (status, series) in results.items():
            if solver != "current_fp32" or status != "gold" or CASES[case] != kind:
                continue
            fields = ["precision_factor", "precision_used"]
            if reuse:
                fields += ["precision_initial", "precision_refactor"]
                if kind == "complex":
                    fields += ["precision8", "precision_separate"]
            actual = {r[k] for r in series for k in fields}
            if actual == {"fp32"}:
                kept.add(case.split("/")[-1])
            paths["/".join(sorted(actual))] += 1
        print(f"  {kind} mixed, across all timed stages {dict(paths)}")
        if rhs_peaks is not None:
            for solver in ("current", "current_fp32", "baseline", "pardiso", "superlu"):
                eligible = [v for (case, name), v in rhs_peaks.items()
                            if name == solver and CASES[case] == kind]
                if eligible:
                    print(f"  {kind} {solver} RHS residual <= 1e-6 including warmup "
                          f"{sum(v <= 1e-6 for v in eligible)}/{len(eligible)} GOLD")
        if not reuse:
            sensitivity = cold_sensitivity(results, kind)
            if sensitivity:
                print(f"  {kind} current pardiso by measured round (G, W)", sensitivity["rounds"])
                if sensitivity["omitted"]:
                    bounds = [(min(column), max(column))
                              for column in zip(*sensitivity["omitted"].values())]
                    print(f"  {kind} current pardiso leave-one-out ranges (G, W)", bounds)
        metrics = ("analyze_ms", "numeric_ms", "initial_solve_ms", "refactor_ms", "solve_ms") if reuse else ("total_ms",)
        for metric in metrics:
            for competitor in ("baseline", "pardiso", "pardiso_noir", "superlu"):
                ratio(kind, "current", competitor, metric)
            ratio(kind, "current_fp32", "current", metric)
            ratio(kind, "current_fp32", "pardiso", metric)
            ratio(kind, "current_fp32", "baseline_fp32", metric)
            ratio(kind, "current_fp32", "current", metric, cases=kept, subset="FP32 retained")
            if rhs_peaks is not None and metric in ("total_ms", "refactor_ms"):
                for candidate, reference in (("current", "pardiso"), ("current", "baseline"),
                                             ("current_fp32", "pardiso"), ("current_fp32", "current")):
                    selected = rhs_screen(results, kind, candidate, reference, rhs_peaks)
                    ratio(kind, candidate, reference, metric, cases=selected, subset="RHS residual <= 1e-6")
        if reuse:
            ratio(kind, "current", "current", "refactor_ms", reference_metric="numeric_ms")
    if reuse:
        for solver in ("current", "current_fp32", "baseline", "pardiso", "pardiso_noir"):
            ratio("complex", solver, solver, "solve8_ms", reference_metric="separate8_ms")
        for competitor in ("baseline", "pardiso", "pardiso_noir"):
            ratio("complex", "current", competitor, "solve8_ms")
        for metric in ("analyze_ms", "numeric_ms", "refactor_ms", "solve_ms"):
            for solver in ("current_1t", "current"):
                ratio("real", solver, "klu", metric)
                ratio("real", solver, "klu", metric, cases=CIRCUITS - {"rajat24"}, subset="except rajat24")
            ratio("real", "current_1t", "baseline_1t", metric)
    else:
        ratio("complex", "current", "baseline", "total_ms", extended=True)


def check_complex(arch, cases, results, errors):
    gold = sum(results[name, "current"][0] == "gold"
               for name, kind in CASES.items() if kind == "complex")
    control = "Bai/dwg961a"
    check(cases[control][0] == 961 and cases[control][2] == 705,
          arch, "unexpected singular control")
    check(results[control, "current"][0] == "error"
          and "StructurallySingular" in errors[control, "current"][1],
          arch, "expected structural rejection")
    check(gold == 22, arch, "complex accuracy target missed", gold)


def audit_confirm(root, reference=HERE, hosts=HOSTS):
    """Independent confirmation on the complete complex panel, with no extension."""
    check(sum(kind == "complex" for kind in CASES.values()) == 23, "complex manifest")
    software = {}
    for arch in hosts:
        peaks = {}
        env, cases, results, errors = read_suite(root, arch, False, rhs_peaks=peaks, confirm=True)
        old, inputs, prior, _ = read_suite(reference, arch, False)
        for key in ("source_sha256", "python", "numpy", "scipy", "rustc"):
            check(software.setdefault(key, env[key]) == env[key], arch, key, "different builds")
            if key != "source_sha256":
                check(env[key] == old[key], arch, key, "changed software")
        for case, dims in cases.items():
            check(inputs[case] == dims, arch, case, "different input")
            if prior[case, "pardiso"][0] == "gold":
                check(results[case, "pardiso"][0] == "gold", arch, case, "lost reference coverage")
        check_complex(arch, cases, results, errors)
        print(arch, "confirmation", env["source_sha256"])
        for key, reason in errors.items():
            print(" ", *key, *reason)
        screen = rhs_screen(results, "complex", "current", "pardiso", peaks)
        for label, subset in (("primary", None), ("relative residual", screen)):
            score = summarize(results, "complex", "current", "pardiso", cases=subset)
            check(score is not None, arch, "no common inputs")
            print(" ", label, {k: v for k, v in score.items() if k != "samples"})
        print("  sensitivity", cold_sensitivity(results, "complex"))


def audit(root=HERE):
    check(Counter(CASES.values()) == {"complex": 23, "real": 25}, "case manifest changed")
    check(set(CASES) == set(HASHES), "unexpected hash manifest")
    inputs, software = {}, {}
    for arch in HOSTS:
        pinned = {}
        for reuse in (False, True):
            peaks = {}
            env, cases, results, errors = read_suite(root, arch, reuse, rhs_peaks=peaks)
            for key in ("source_sha256", "python", "numpy", "scipy", "rustc", "baseline_fp32"):
                check(software.setdefault(key, env[key]) == env[key], arch, key, "different builds")
            for key in ("binaries", "cpu_socket_core", "machine", "zone"):
                check(pinned.setdefault(key, env[key]) == env[key], arch, key, "host or binaries changed")
            if reuse:
                check(software.setdefault("klu", env["klu"]) == env["klu"], arch, "KLU version")
            for case, value in cases.items():
                check(inputs.setdefault(case, value) == value, case, "different inputs across runs")
            print(arch, "reuse" if reuse else "alpha", env["source_sha256"])
            for key, reason in errors.items():
                print(" ", *key, *reason)
            report(results, reuse, peaks)
            if not reuse:
                check_complex(arch, cases, results, errors)
    check(inputs.keys() == CASES.keys(), "missing cases")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--confirm"]:
        audit_confirm(Path(sys.argv[2]) if len(sys.argv) > 2 else HERE)
    else:
        audit(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE)
