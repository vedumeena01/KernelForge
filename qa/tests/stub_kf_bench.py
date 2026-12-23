"""TEST ONLY stand-in for kf_bench. It runs no kernel and measures nothing.

Every document it writes carries fixture=true, which qa/check.py and
qa/verify_results.py reject in real mode. KF_STUB_FAULT injects one defect.
"""
import argparse
import csv
import json
import math
import os
import random
import struct
import sys
import time
from pathlib import Path

FAULT = os.environ.get("KF_STUB_FAULT", "")
RANK = {"matmul": 3, "transpose": 2, "reduce": 1, "vector": 1}
VARIANTS = {"cpu": {op: ["reference"] for op in RANK},
            "cuda": {"matmul": ["naive", "tiled"], "transpose": ["naive", "tiled", "padded"],
                     "reduce": ["basic", "warp"], "vector": ["unfused", "fused"]}}
SMOKE = {"matmul": "31x37x17", "transpose": "31x37", "reduce": "1003", "vector": "1003"}
COLUMNS = ("run_id,backend,device,op,shape,variant,dtype,scope,status,correct,iterations,warmup,"
           "median_ms,p95_ms,min_ms,max_ms,mean_ms,stddev_ms,gflops,gbps,reason").split(",")


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def stop(code, message):
    print("stub (TEST ONLY): " + message, file=sys.stderr)
    sys.exit(code)


class Parser(argparse.ArgumentParser):
    def error(self, message):
        stop(2, message)


def compute(op, d, inputs):
    """Deliberately plain sequential FP32 arithmetic."""
    if op == "matmul":
        (m, n, k), (a, b) = d, inputs
        out = []
        stride = m if FAULT == "wrong_stride" else k
        for i in range(m):
            for j in range(n):
                s = 0.0
                for p in range(k):
                    s = f32(s + f32(a[(i * stride + p) % len(a)] * b[p * n + j]))
                out.append(s)
        return out
    if op == "transpose":
        (m, n), a = d, inputs[0]
        if FAULT == "swapped_axes":
            return list(a)
        return [a[i * n + j] for j in range(n) for i in range(m)]
    if op == "reduce":
        s = 0.0
        x = inputs[0][:-1] if FAULT == "omit_last" and d[0] > 1 else inputs[0]
        for v in x:
            s = f32(s + v)
        return [s]
    return [f32(2 * x + y) for x, y in zip(*inputs)]


def main():
    p = Parser(prog="kf_bench")
    p.add_argument("--backend", choices=("cpu", "cuda"), required=True)
    p.add_argument("--op", choices=("all", *RANK), required=True)
    p.add_argument("--suite", choices=("smoke", "full"), required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--iterations", type=int, default=30)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--variant")
    p.add_argument("--shape")
    p.add_argument("--dump-output", action="store_true")
    a = p.parse_args()
    if FAULT == "hang":
        time.sleep(60)
    if FAULT == "crash":
        os.abort()
    if not (0 < a.iterations < 2 ** 31 and 0 <= a.warmup < 2 ** 31):
        stop(2, "counts out of range")
    if a.op == "all" and (a.variant is not None or a.shape is not None or a.dump_output):
        stop(2, "choose one concrete op")
    if a.dump_output and (a.variant is None or a.shape is None):
        stop(2, "--dump-output needs op, variant and shape")
    d = None
    if a.shape is not None:
        parts = a.shape.split("x")
        ok = all(s.isascii() and s.isdigit() for s in parts) and len(parts) == RANK[a.op]
        d = tuple(map(int, parts)) if ok else ()
        if FAULT == "accept_zero" and 0 in d:
            sys.exit(0)
        if not ok or min(d) < 1 or max(d) >= 2 ** 31:
            stop(2, "invalid shape " + repr(a.shape))
        m, n, k = (d + (1, 1))[:3]
        largest = max(m * k, k * n, m * n) if a.op == "matmul" else m * n
        if a.dump_output and largest > 65536:
            stop(2, "dump too large")
    if a.variant is not None and a.variant not in VARIANTS[a.backend][a.op]:
        stop(2, "unknown variant")
    backend = a.backend
    if backend == "cuda" and "gpu" not in os.environ.get("KF_STUB_HAS", ""):
        if FAULT != "silent_fallback":
            stop(3, "CUDA backend unavailable")
        backend = "cpu"
    if FAULT == "one_variant_unavailable" and a.variant == "warp":
        stop(3, "variant not runnable here")
    out = Path(a.out)
    if out.exists() and any(out.iterdir()) and FAULT != "overwrite":
        stop(2, "output folder is not empty")
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(1 if FAULT == "ignore_seed" else a.seed)

    def values(n):
        return [f32(rng.uniform(-1, 1)) for _ in range(n)]

    if a.dump_output:
        n = math.prod(d)
        inputs = {"matmul": lambda: [values(d[0] * d[2]), values(d[2] * d[1])], "transpose": lambda: [values(n)],
                  "reduce": lambda: [values(n)], "vector": lambda: [values(n), values(n)]}[a.op]()
        (out / "case.json").write_text(json.dumps({
            "fixture": True, "op": a.op, "shape": a.shape, "variant": a.variant, "backend": backend,
            "seed": a.seed, "inputs": inputs, "output": compute(a.op, d, inputs)}), encoding="utf-8")
        return
    # Synthetic timing rows, so that downstream tooling can be exercised.
    head = {"run_id": f"fixture-{time.time_ns()}", "backend": backend, "device": "TEST ONLY device"}
    rows, samples = [], {}
    for op in RANK if a.op == "all" else [a.op]:
        for v in VARIANTS[backend][op]:
            s = sorted(rng.uniform(1, 2) for _ in range(a.iterations))
            n, shape = len(s), a.shape or SMOKE[op]
            size = math.prod(map(int, shape.split("x")))
            mean = math.fsum(s) / n
            med = (s[(n - 1) // 2] + s[n // 2]) / 2
            samples[str(len(rows))] = s
            rows.append({**head, "op": op, "shape": shape, "variant": v, "dtype": "fp32",
                         "scope": "compute" if backend == "cpu" else "kernel", "status": "ok", "correct": True,
                         "iterations": n, "warmup": a.warmup, "median_ms": med, "p95_ms": s[math.ceil(.95 * n) - 1],
                         "min_ms": s[0], "max_ms": s[-1], "mean_ms": mean,
                         "stddev_ms": math.sqrt(sum((x - mean) ** 2 for x in s) / n),
                         "gflops": 2 * size / (med * 1e6) if op == "matmul" else None,
                         "gbps": 8 * size / (med * 1e6) if op == "transpose" else None, "reason": ""})
    docs = {"hardware.json": {**head, "os": "TEST ONLY", "compiler": "none", "flags": "none", "driver": None,
                              "toolkit": None, "compute_capability": None, "seed": a.seed},
            "benchmarks.json": {"schema_version": 1, "run_id": head["run_id"], "rows": rows},
            "samples.json": samples}
    for name, doc in docs.items():
        (out / name).write_text(json.dumps({"fixture": True, **doc}), encoding="utf-8")
    with open(out / "benchmarks.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for r in rows:
            w.writerow(["" if r[c] is None else str(r[c]).lower() if isinstance(r[c], bool) else r[c] for c in COLUMNS])


if __name__ == "__main__":
    main()
