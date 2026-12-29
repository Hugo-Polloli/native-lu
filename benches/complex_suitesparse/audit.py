"""Fail closed on missing cases, incomplete pairs, and non-GOLD samples."""
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES = {f"{g}/{n}": kind for kind, g, n in json.loads((HERE / "manifest.json").read_text())}
assert Counter(CASES.values()) == {"complex": 23, "real": 5}


def audit(arch):
    env = json.loads((HERE / f"bench_env_complex_{arch}.json").read_text())
    assert len(env["affinity"]) == 8 and env["mtype"] == 13
    assert "2026.3" in env["mkl_smoke"] and "NThr:8" in env["mkl_smoke"]
    rows = defaultdict(list)
    inputs = {}
    with (HERE / f"results_complex_{arch}.csv").open(newline="") as file:
        for r in csv.DictReader(file):
            name = r["id"]
            assert name in CASES and r["status"] in {"gold", "timeout", "error"}, r
            key = (int(r["n"]), int(r["nnz"]), r["mtx_sha256"])
            assert key[0] > 0 and key[1] > 0 and len(key[2]) == 64
            assert inputs.setdefault(name, key) == key
            rows[name, r["solver"]].append(r)
    assert inputs.keys() == CASES.keys()
    times = {}
    counts = defaultdict(Counter)
    for name, kind in CASES.items():
        solvers = ["current", "pardiso", "superlu"] if kind == "complex" else ["current", "baseline"]
        for i, solver in enumerate(solvers):
            key = name, solver
            samples = rows.pop(key)
            assert 1 <= len(samples) <= 4
            for j, r in enumerate(samples):
                assert int(r["repeat"]) == j - 1 and int(r["order"]) == (i - j) % len(solvers)
                if r["status"] != "gold":
                    assert j == len(samples) - 1 and r["reason"]
                    print(name, solver, r["status"], r["reason"])
                    break
                assert 0 <= float(r["eta"]) <= 1e-10
                t = float(r["total_ms"])
                assert math.isfinite(t) and t > 0
                assert math.isclose(t, float(r["factor_ms"]) + float(r["solve_ms"]))
            else:
                assert len(samples) == 4
                times[key] = statistics.median(float(s["total_ms"]) for s in samples[1:])
            counts[kind, solver][samples[-1]["status"]] += 1
    assert not rows
    print(arch, dict(counts))
    for competitor in ("pardiso", "superlu", "baseline"):
        pairs = [(n, times[n, "current"], times[n, competitor]) for n in CASES
                 if (n, "current") in times and (n, competitor) in times]
        ratios = [other / current for _, current, other in pairs]
        print(competitor, "pairs", len(pairs), "wins", sum(r > 1 for r in ratios),
              "G", round(statistics.geometric_mean(ratios), 4),
              "W", round(sum(p[2] for p in pairs) / sum(p[1] for p in pairs), 4))
        for (name, current, other), ratio in zip(pairs, ratios):
            print(f"{name} {current:.4f} {other:.4f} {ratio:.4f}x")
    return inputs, env["source_sha256"]


if __name__ == "__main__":
    xeon = audit("xeon")
    epyc = audit("epyc")
    assert xeon == epyc
