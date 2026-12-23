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
        assert len(t) == r["iterations"] > 0 and r["warmup"] >= 0
        assert all(math.isfinite(x) and x > 0 for x in t)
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
    # A 100 ns clock tick must stay small against a batch even for a one-element case, so
    # neighbouring samples cannot jump by whole ticks per call.
    flat = read(invoke("--op reduce --shape 1") / "samples.json")["0"]
    assert min(flat) > 0 and len(set(flat)) > 5, flat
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


