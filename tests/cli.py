"""Independent v1 checks. Run in a writable scratch directory."""
import csv
import json
import math
from pathlib import Path
import statistics as st
import subprocess
import sys
import tempfile

exe = Path(sys.argv[1]).resolve()
backend = sys.argv[2]
columns = ("run_id backend device op shape variant dtype scope status correct iterations warmup "
           "median_ms p95_ms min_ms max_ms mean_ms stddev_ms gflops gbps reason").split()
seen = set()


def read(path):
    return json.loads(path.read_text(encoding="utf8"), parse_constant=lambda x: int(x))


def inspect(folder, mode="cpu", skipped=False):
    hw = read(folder / "hardware.json")
    doc = read(folder / "benchmarks.json")
    samples = read(folder / "samples.json")
    assert doc["schema_version"] == 1 and doc["run_id"] == hw["run_id"]
    assert hw["run_id"] and hw["run_id"] not in seen
    seen.add(hw["run_id"])
    assert set("device os compiler flags driver toolkit compute_capability seed".split()) <= hw.keys()
    assert hw["backend"] == mode and hw["device"]
    keys = set()
    with (folder / "benchmarks.csv").open(newline="", encoding="utf8") as f:
        table = csv.DictReader(f)
        assert table.fieldnames == columns
        rows = list(table)
    assert len(rows) == len(doc["rows"]) > 0
    assert set(samples) == (set() if skipped else set(map(str, range(len(rows)))))
    for i, (r, c) in enumerate(zip(doc["rows"], rows)):
        assert set(r) == set(columns)
        for key, value in r.items():
            if isinstance(value, float):
                assert math.isfinite(value) and float(c[key]) == value
            else:
                assert c[key] == (value if isinstance(value, str) else "" if value is None else json.dumps(value))
        assert all(r[k] == hw[k] for k in columns[:3])
        key = tuple(r[k] for k in columns[:8])
        assert key not in keys and all(key) and r["dtype"] == "fp32"
        keys.add(key)
        if skipped:
            assert r["correct"] is False and r["status"] == "skipped" and r["reason"]
            assert all(r[k] is None for k in columns[12:20])
            continue
        assert r["correct"] is True and r["status"] == "ok"
        t = samples[str(i)]
        assert isinstance(t, list) and len(t) == r["iterations"] > 0 and r["warmup"] >= 0
        assert all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0 for x in t)
        values = [st.median(t), sorted(t)[math.ceil(.95*len(t))-1], min(t), max(t), st.mean(t), st.pstdev(t)]
        for k, x in zip(columns[12:18], values):
            assert math.isclose(r[k], x, abs_tol=1e-14)
        dims = list(map(int, r["shape"].split("x")))
        n = math.prod(dims)
        op = r["op"]
        if op == "matmul":
            m, p, k = dims
            src, dst = (m+p)*k, m*p
        else:
            src, dst = n*(2 if op == "vector" else 1), 1 if op == "reduce" else n
        traffic = {"h2d": src, "d2h": dst}.get(r["scope"])
        flop = op == "matmul" and traffic is None
        work = 2*n if flop else 4*(traffic or src+dst)
        assert math.isclose(r["gflops" if flop else "gbps"], work/(values[0]*1e6))
        assert r["gbps" if flop else "gflops"] is None
    return doc["rows"]


def invoke(args, rc=0, mode="cpu", path=None):
    path = path or root / str(len(list(root.iterdir())))
    cmd = [exe, "--backend", mode, "--suite", "smoke", "--out", path, *args.split()]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    assert result.returncode == rc, (cmd, result.returncode, result.stderr)
    if rc:
        assert result.stderr
    return path


def dump(op, shape, variant, mode):
    p = invoke(f"--op {op} --variant {variant} --shape {shape} --seed 42 --dump-output "
               "--iterations 2 --warmup 0", mode=mode)
    rows = inspect(p, mode)
    assert {r["scope"] for r in rows} == ({"compute"} if mode == "cpu" else {"kernel","end_to_end","h2d","d2h"})
    d = read(p / "case.json")
    assert [d[k] for k in ("op","shape","variant","backend","seed")] == [op,shape,variant,mode,42]
    a, *rest = d["inputs"]
    dims = list(map(int, shape.split("x")))
    if op == "matmul":
        m,n,k = dims
        b, = rest
        expected = [sum(x*y for x,y in zip(a[i*k:(i+1)*k], b[j::n])) for i in range(m) for j in range(n)]
    elif op == "transpose":
        m,n = dims
        expected = a if variant == "copy" else [x for j in range(n) for x in a[j::n]]
    elif op == "vector":
        expected = [2*x+y for x,y in zip(a, rest[0])]
    else:
        expected = [math.fsum(a)]
    assert d["output"] == expected
    return d


def write_synthetic_run(folder, run_id, samples_list, *, stats_override=None,
                        samples_override=None, raw_samples_text=None):
    folder.mkdir(parents=True, exist_ok=True)
    hw = {
        "run_id": run_id,
        "backend": "cpu",
        "device": "CPU-Test",
        "os": "TestOS",
        "compiler": "TestCC",
        "flags": "Release C++17 -O3",
        "driver": None,
        "toolkit": None,
        "compute_capability": None,
        "seed": 1234,
        "case_order": "forward",
    }
    valid_numeric = (
        len(samples_list) > 0
        and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0 for x in samples_list)
    )
    if valid_numeric:
        med = st.median(samples_list)
        stats = {
            "median_ms": med,
            "p95_ms": sorted(samples_list)[math.ceil(0.95 * len(samples_list)) - 1],
            "min_ms": min(samples_list),
            "max_ms": max(samples_list),
            "mean_ms": st.mean(samples_list),
            "stddev_ms": st.pstdev(samples_list),
            "gflops": None,
            "gbps": (4 * 2) / (med * 1e6),
        }
    else:
        # Placeholder finite stats so negative tests isolate sample validation.
        stats = {
            "median_ms": 3.4e-6,
            "p95_ms": 3.4e-6,
            "min_ms": 3.4e-6,
            "max_ms": 3.4e-6,
            "mean_ms": 3.4e-6,
            "stddev_ms": 0.0,
            "gflops": None,
            "gbps": (4 * 2) / (3.4e-6 * 1e6),
        }
    if stats_override:
        stats.update(stats_override)
    row = {
        "run_id": run_id,
        "backend": "cpu",
        "device": "CPU-Test",
        "op": "reduce",
        "shape": "1",
        "variant": "reference",
        "dtype": "fp32",
        "scope": "compute",
        "status": "ok",
        "correct": True,
        "iterations": 30,
        "warmup": 5,
        **stats,
        "reason": "",
    }
    (folder / "hardware.json").write_text(json.dumps(hw), encoding="utf8")
    (folder / "benchmarks.json").write_text(
        json.dumps({"schema_version": 1, "run_id": run_id, "rows": [row]}), encoding="utf8"
    )
    with (folder / "benchmarks.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerow([
            row[k] if isinstance(row[k], str) else "" if row[k] is None else json.dumps(row[k])
            for k in columns
        ])
    if raw_samples_text is not None:
        (folder / "samples.json").write_text(raw_samples_text, encoding="utf8")
    else:
        payload = {"0": samples_list} if samples_override is None else samples_override
        (folder / "samples.json").write_text(json.dumps(payload), encoding="utf8")
    return folder


def run_validator_regressions(base):
    # Valid quantized timings: 1 distinct positive value (all identical ticks).
    one_val = [3.3935546875e-06] * 30
    rows_one = inspect(write_synthetic_run(base / "reg-one", "reg-quant-1", one_val))
    assert len(rows_one) == 1 and rows_one[0]["iterations"] == 30
    assert (rows_one[0]["op"], rows_one[0]["shape"], rows_one[0]["scope"]) == ("reduce", "1", "compute")

    # Valid quantized timings: 5 distinct positive values (exact CI quantization pattern).
    five_vals = [
        3.3935546875e-06, 3.399658203125e-06, 3.41796875e-06,
        3.424072265625e-06, 3.448486328125e-06,
    ] * 6
    assert len(set(five_vals)) == 5 and len(five_vals) == 30
    rows_five = inspect(write_synthetic_run(base / "reg-five", "reg-quant-5", five_vals))
    assert len(rows_five) == 1 and rows_five[0]["iterations"] == 30

    def expect_reject(name, run_id, samples_list, expected_exc=AssertionError, **kwargs):
        folder = write_synthetic_run(base / name, run_id, samples_list, **kwargs)
        try:
            inspect(folder)
        except expected_exc:
            return
        raise AssertionError(f"Expected inspect() to reject {name}")

    # Reject zero, negative, nonfinite, missing, boolean, and statistically inconsistent samples.
    expect_reject("reg-zero", "reg-zero", [0.0, *one_val[1:]])
    expect_reject("reg-neg", "reg-neg", [-1e-6, *one_val[1:]])
    expect_reject("reg-bool", "reg-bool", [True, *one_val[1:]])
    expect_reject("reg-null", "reg-null", [None, *one_val[1:]])
    for tok_name, tok in [("nan", "NaN"), ("inf", "Infinity"), ("neginf", "-Infinity")]:
        raw = '{"0":[' + ",".join([tok] + [repr(x) for x in one_val[1:]]) + "]}"
        expect_reject(f"reg-{tok_name}", f"reg-{tok_name}", one_val, expected_exc=(AssertionError, ValueError), raw_samples_text=raw)
    expect_reject("reg-missing-key", "reg-missing-key", one_val, samples_override={})
    expect_reject("reg-missing-item", "reg-missing-item", one_val[:-1])
    expect_reject("reg-bad-median", "reg-bad-median", five_vals, stats_override={"median_ms": 9.9e-6})
    expect_reject("reg-bad-p95", "reg-bad-p95", five_vals, stats_override={"p95_ms": 3.0e-6})
    expect_reject("reg-bad-min", "reg-bad-min", five_vals, stats_override={"min_ms": 3.0e-6})
    expect_reject("reg-bad-max", "reg-bad-max", five_vals, stats_override={"max_ms": 4.0e-6})
    expect_reject("reg-bad-mean", "reg-bad-mean", five_vals, stats_override={"mean_ms": 3.5e-6})
    expect_reject("reg-bad-stddev", "reg-bad-stddev", five_vals, stats_override={"stddev_ms": 1.0e-6})
    expect_reject("reg-bad-gbps", "reg-bad-gbps", five_vals, stats_override={"gbps": 1.0})


def run_batching_contract_test():
    """Deterministic model of src/main.cpp CPU batching under a 100 ns quantized clock."""
    tick_ms = 1e-4       # 100 ns clock tick
    target_ms = 0.05     # batch threshold in src/main.cpp
    max_repeat = 1 << 20

    def quantized_ms(true_ms):
        return math.floor(true_ms / tick_ms) * tick_ms

    def choose_repeat(per_call_ms):
        repeat = 1
        while repeat < max_repeat and quantized_ms(repeat * per_call_ms) < target_ms:
            repeat *= 2
        return repeat

    # Tiny one-element reduction (3.4e-6 ms = 3.4 ns): unbatched falls below one 100 ns tick.
    tiny_per_call = 3.4e-6
    assert quantized_ms(tiny_per_call) == 0.0
    rep = choose_repeat(tiny_per_call)
    batched_ms = quantized_ms(rep * tiny_per_call)
    assert batched_ms >= target_ms
    assert tick_ms / batched_ms <= 0.002 + 1e-12  # <= 0.2% single-tick resolution error
    assert (batched_ms / rep) > 0 and math.isfinite(batched_ms / rep)

    # Already above threshold: batching stays at repeat=1.
    assert choose_repeat(0.1) == 1
    # Pathological zero-time call: terminates cleanly at max_repeat without hanging.
    assert choose_repeat(0.0) == max_repeat
    # Confirm src/main.cpp keeps the same batching threshold and cap.
    src_main = (Path(__file__).resolve().parent.parent / "src" / "main.cpp").read_text(encoding="utf8")
    assert "repeat<(1<<20) && batch(repeat)<0.05" in src_main


def exercise(mode):
    variants = {"vector":["unfused","fused"], "matmul":["naive","tiled","tiled32"],
                "transpose":["naive","tiled","padded","tiled16","padded16","copy"], "reduce":["basic","warp"]}
    for n in [1,31,32,33,63,64,65]:
        for op, names in variants.items():
            shape = {"matmul":f"{n}x37x17","transpose":f"{n}x37"}.get(op,str(n))
            for v in names if mode=="cuda" else ["reference"]:
                dump(op,shape,v,mode)
    for v in variants["reduce"] if mode=="cuda" else ["reference"]:
        assert dump("reduce","65521",v,mode) == dump("reduce","65521",v,mode)


with tempfile.TemporaryDirectory(dir=".") as tmp:
    root = Path(tmp)
    assert "--shape" in subprocess.check_output([exe,"--help"], text=True)
    p = invoke("--op all")
    rows = inspect(p)
    hw_flags = read(p / "hardware.json")["flags"]
    assert len(rows)==4 and all(r["iterations"]==30 and r["warmup"]==5 for r in rows)
    before = (p/"benchmarks.json").read_bytes()
    invoke("--op all",2,path=p)
    assert before == (p/"benchmarks.json").read_bytes()
    for bad in ["", "--op all --variant reference", "--op all --shape 2", "--op vector --dump-output",
                "--op vector --variant fused", "--op bad", "--op reduce --warmup -1",
                "--op reduce --iterations 0", "--op vector --seed 4294967296", "--op vector --unknown",
                "--op matmul --shape 1x65537x1 --variant reference --dump-output",
                "--op matmul --shape 65536x2x1 --variant reference --dump-output",
                "--op matmul --shape 1x1x65537 --variant reference --dump-output"]:
        invoke(bad,2)
    for bad in ["0","-1","1x","1X1","1x1x1","4294967296","2.5","1xx2","01x2","1x03"]:
        invoke("--op transpose --shape "+bad,2)
    inspect(invoke("--op vector --shape 100000000",3),skipped=True)
    exercise("cpu")
    # Same cases, opposite order, and the order is recorded.
    forward = invoke("--op all --iterations 2 --warmup 0")
    backward = invoke("--op all --iterations 2 --warmup 0 --reverse")
    order = [[(r["op"], r["shape"], r["variant"]) for r in inspect(p)] for p in (forward, backward)]
    assert order[0] == order[1][::-1] and len(set(order[0])) == 4
    assert [read(p / "hardware.json")["case_order"] for p in (forward, backward)] == ["forward", "reverse"]
    invoke("--op all --reverse --reverse", 2)
    # Validate the one-element reduction through inspect() without depending on
    # real clock jitter creating >5 distinct sample values.
    flat_rows = inspect(invoke("--op reduce --shape 1"))
    assert len(flat_rows) == 1
    flat_row = flat_rows[0]
    assert (
        flat_row["op"],
        flat_row["shape"],
        flat_row["variant"],
        flat_row["scope"],
        flat_row["iterations"],
        flat_row["warmup"],
    ) == ("reduce", "1", "reference", "compute", 30, 5)
    run_validator_regressions(root)
    run_batching_contract_test()
    assert "not recorded" in hw_flags or "Release" not in hw_flags or "O" in hw_flags.split("C++17")[-1], hw_flags
    if backend == "cpu":
        invoke("--op all",3,"cuda")
    else:
        exercise("cuda")
        for v in ("basic", "warp"):
            inspect(invoke(f"--op reduce --shape 65537 --variant {v} --iterations 2", mode="cuda"), "cuda")
        inspect(invoke("--op all --iterations 2",mode="cuda"),"cuda")
    for path in sys.argv[3:]:
        print(path, len(inspect(Path(path))), "rows verified")
    print("CLI checks passed", backend, len(seen), "runs inspected")


