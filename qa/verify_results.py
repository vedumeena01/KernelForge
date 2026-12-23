#!/usr/bin/env python3
"""Validate one kf_bench result folder (contract v1) from its raw samples.

Exit codes
  0  valid, and at least one row was measured
  1  invalid data, an unsupported claim, or a slowdown with --fail-on-slowdown
  2  bad usage or missing folder
  3  structurally valid, but nothing was measured (skipped or failed rows only)

Rounding allowance for a time x in ms: 1e-6 + 1e-5*|x|, so files may print six
decimals or six significant digits. Every statistic is recomputed from samples.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check import CheckError, OPS, RANK, VARIANTS, load_json  # shared strict JSON and names  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

# Unit tests flip this. A real run must never accept a synthetic document.
ALLOW_FIXTURE_DEFAULT = False

COLUMNS = ("run_id,backend,device,op,shape,variant,dtype,scope,status,correct,iterations,warmup,"
           "median_ms,p95_ms,min_ms,max_ms,mean_ms,stddev_ms,gflops,gbps,reason").split(",")
KEY = COLUMNS[:8]
TEXT = KEY + ["status", "reason"]
COUNTS = ("iterations", "warmup")
TIMES = ("median_ms", "p95_ms", "min_ms", "max_ms", "mean_ms", "stddev_ms")
NUMBERS = TIMES + ("gflops", "gbps")
HARDWARE = ("run_id", "backend", "device", "os", "compiler", "flags", "driver", "toolkit",
            "compute_capability", "seed")
SCOPES = {"cpu": ("compute", "end_to_end"), "cuda": ("kernel", "end_to_end", "h2d", "d2h")}
BASELINE = {"matmul": "naive", "transpose": "naive", "reduce": "basic", "vector": "unfused"}
PRIVATE = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]|/home/[^/\s]+|/Users/[^/\s]+|/root/")
PLAUSIBLE_MS = (1e-9, 1e12)  # outside this no timer reading is credible
PROFILE_MARKER = "PROFILED_RUN.json"
SHORT_KERNEL_MS = 0.02    # below this, launch cost and the ~0.5 us event tick are visible


def is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def is_number(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(float(v))
    except OverflowError:
        return False


def allowance(x):
    return 1e-6 + 1e-5 * abs(x)


def statistics(samples):
    """Contract statistics: central mean, nearest-rank p95, population stddev."""
    s = sorted(map(float, samples))
    n = len(s)
    mean = math.fsum(s) / n
    return {"median_ms": s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2,
            "p95_ms": s[(95 * n + 99) // 100 - 1], "min_ms": s[0], "max_ms": s[-1], "mean_ms": mean,
            "stddev_ms": math.sqrt(math.fsum((x - mean) ** 2 for x in s) / n)}


def dimensions(op, shape):
    if not isinstance(shape, str) or not re.fullmatch(r"[1-9]\d{0,11}(x[1-9]\d{0,11})*", shape):
        return None
    dims = tuple(map(int, shape.split("x")))
    return dims if len(dims) == RANK[op] and math.prod(dims) < 2 ** 63 else None


def baseline_name(row):
    return "reference" if row["backend"] == "cpu" else BASELINE[row["op"]]


def usable(row):
    return row["status"] == "ok" and row["correct"] is True


def speedups(rows):
    """{index: matched baseline median / own median}, only where that is meaningful.

    Baselines, copies, transfers and rows without a matching baseline are absent.
    """
    group = ("run_id", "backend", "device", "op", "shape", "dtype", "scope")
    bases = {tuple(r[k] for k in group): r["median_ms"] for r in rows
             if usable(r) and r["variant"] == baseline_name(r)}
    out = {}
    for i, r in enumerate(rows):
        base = bases.get(tuple(r[k] for k in group))
        if (usable(r) and base and r["scope"] not in ("h2d", "d2h") and "copy" not in r["variant"].lower()
                and r["variant"] != baseline_name(r)):
            out[i] = base / r["median_ms"]
    return out


class Report:
    def __init__(self):
        self.errors, self.warnings, self.notes = [], [], []
        self.rows, self.hardware, self.samples = [], {}, {}
        self.speedups, self.slowdowns, self.measured = {}, [], 0

    def error(self, text):
        self.errors.append(text)

    @property
    def exit_code(self):
        return 1 if self.errors else (0 if self.measured else 3)


def check_hardware(hw, rep):
    if not isinstance(hw, dict):
        rep.error("hardware.json is not an object")
        return {}
    for key in HARDWARE:
        if key not in hw:
            rep.error(f"hardware.json lacks {key}")
        elif hw[key] is None:
            if key in ("run_id", "backend", "device", "seed"):
                rep.error(f"hardware.json {key} must be known")
            elif not (hw.get("backend") == "cpu" and key in ("driver", "toolkit", "compute_capability")):
                rep.warnings.append(f"hardware.json {key} is null; the report must say why")
    for key in ("run_id", "device"):
        if hw.get(key) is not None and (not isinstance(hw[key], str) or not hw[key].strip()):
            rep.error(f"hardware.json {key} must be nonempty text")
    if hw.get("backend") not in list(SCOPES):  # a list also accepts unhashable junk
        rep.error(f"hardware.json backend is {hw.get('backend')!r}")
    if hw.get("seed") is not None and not is_int(hw["seed"]):
        rep.error("hardware.json seed must be an integer")
    if PRIVATE.search(json.dumps(hw, ensure_ascii=False).replace("\\\\", "\\")):
        rep.error("hardware.json contains a personal path")
    return hw


def check_row(i, row, rep):
    """Type and rule checks. Returns True when later checks can use the row."""
    where, before = f"row {i}", len(rep.errors)
    if not isinstance(row, dict):
        rep.error(where + " is not an object")
        return False
    missing = [c for c in COLUMNS if c not in row]
    if missing:
        rep.error(f"{where} lacks {', '.join(missing)}")
        return False
    for c in TEXT:
        if not isinstance(row[c], str) or (c != "reason" and not row[c].strip()):
            rep.error(f"{where} {c} must be {'text' if c == 'reason' else 'nonempty text'}, got {row[c]!r}")
    if not isinstance(row["correct"], bool):
        rep.error(f"{where} correct must be a boolean, got {row['correct']!r}")
    for c in COUNTS:
        if not (is_int(row[c]) and row[c] >= 0) and not (row[c] is None and row["status"] != "ok"):
            rep.error(f"{where} {c} must be a nonnegative integer, got {row[c]!r}")
    for c in NUMBERS:
        if row[c] is not None and (not is_number(row[c]) or row[c] < 0):
            rep.error(f"{where} {c} must be null or a finite nonnegative number, got {row[c]!r}")
    if len(rep.errors) > before:
        return False
    if row["op"] not in OPS:
        rep.error(f"{where} unknown op {row['op']!r}")
        return False
    if row["backend"] not in SCOPES:
        rep.error(f"{where} unknown backend {row['backend']!r}")
        return False
    if row["scope"] not in SCOPES[row["backend"]]:
        rep.error(f"{where} scope {row['scope']!r} is impossible for backend {row['backend']}")
    if row["dtype"] != "fp32":
        rep.error(f"{where} dtype must be fp32")
    if dimensions(row["op"], row["shape"]) is None:
        rep.error(f"{where} invalid {row['op']} shape {row['shape']!r}")
    if row["status"] == "ok":
        if not row["correct"]:
            rep.error(f"{where} is ok but not correct; an incorrect result has no timing")
        if row["iterations"] < 1:
            rep.error(f"{where} is ok with zero iterations")
        for c in TIMES:
            if row[c] is None or row[c] > PLAUSIBLE_MS[1] or (row[c] < PLAUSIBLE_MS[0] and c != "stddev_ms"):
                rep.error(f"{where} {c} must be positive and plausible for a measured row")
        for c in ("gflops", "gbps"):
            if row[c] == 0:
                rep.error(f"{where} {c} must be positive or null")
    elif row["status"] in ("skipped", "failed"):
        if row["correct"]:
            rep.error(f"{where} is {row['status']} but claims correct=true")
        if not row["reason"].strip():
            rep.error(f"{where} is {row['status']} without a reason")
        shown = [c for c in NUMBERS if row[c] is not None]
        if shown:
            rep.error(f"{where} is {row['status']} but reports {', '.join(shown)}")
    else:
        rep.error(f"{where} unknown status {row['status']!r}")
    return len(rep.errors) == before


def check_statistics(i, row, samples, rep):
    where = f"row {i} ({row['op']} {row['shape']} {row['variant']})"
    if not isinstance(samples, list) or not samples:
        rep.error(where + " has no raw samples")
        return
    if not all(is_number(x) and PLAUSIBLE_MS[0] <= x <= PLAUSIBLE_MS[1] for x in samples):
        rep.error(where + " has a nonpositive, implausible or non-numeric sample")
        return
    if len(samples) != row["iterations"]:
        rep.error(f"{where} has {len(samples)} samples but iterations={row['iterations']}")
    want = statistics(samples)
    for c in TIMES:
        # Rounding of samples moves a stddev in proportion to the samples' size.
        tol = allowance(want["max_ms"] if c == "stddev_ms" else want[c])
        if abs(row[c] - want[c]) > tol:
            rep.error(f"{where} {c}={row[c]!r}, samples give {want[c]:.9g} (allowance {tol:.2g})")
    if len(samples) >= 5 and len(set(samples)) == 1:
        rep.warnings.append(where + " has identical samples; check the timer resolution")


def check_rate(i, row, rep):
    where = f"row {i} ({row['op']} {row['shape']} {row['variant']})"
    dims, ms = dimensions(row["op"], row["shape"]), row["median_ms"]
    native = row["scope"] in ("kernel", "compute")
    transfer = row["scope"] in ("h2d", "d2h")

    def compare(column, amount, formula):
        value = row[column]
        if value is None:
            if native:
                rep.error(f"{where} lacks {column}; expected {formula}")
            return
        want = amount / (ms * 1e6)
        tol = 1e-6 + want * (1e-5 + allowance(ms) / ms)
        if abs(value - want) > tol:
            rep.error(f"{where} {column}={value!r}, {formula} gives {want:.9g}")

    if row["gflops"] is not None and (transfer or row["op"] == "transpose" or "copy" in row["variant"].lower()):
        rep.error(where + " claims GFLOP/s for work without arithmetic")
        return
    op = row["op"]
    elements = math.prod(dims)
    if op == "matmul":
        m, n, k = dims
        source, dest = (m + n) * k, m * n
    elif op == "transpose":
        source = dest = elements
    elif op == "reduce":
        source, dest = elements, 1
    else:
        source, dest = 2 * elements, elements

    if transfer:
        count = source if row["scope"] == "h2d" else dest
        compare("gbps", 4 * count, "directional FP32 bytes/(median_ms*1e6)")
    elif op == "matmul":
        compare("gflops", 2 * elements, "2*M*N*K/(median_ms*1e6)")
        if row["gbps"] is not None:
            compare("gbps", 4 * (source + dest), "logical matrix bytes/(median_ms*1e6)")
    else:
        # v1 logical bytes exclude intermediate scratch, even for unfused kernels.
        if op == "transpose" or row["gbps"] is not None:
            compare("gbps", 4 * (source + dest), "logical FP32 bytes/(median_ms*1e6)")
        if op in ("reduce", "vector") and row["gflops"] is not None:
            count = elements - 1 if op == "reduce" else 2 * elements
            compare("gflops", count, "logical FLOPs/(median_ms*1e6)")



def parse_cell(column, text):
    """Convert one CSV cell; raises ValueError for any non-contract spelling."""
    if column in TEXT:
        return text
    if column == "correct":
        return {"true": True, "false": False}[text]
    if text == "":
        return None
    if column in COUNTS:
        if not re.fullmatch(r"0|[1-9]\d*", text):
            raise ValueError
        return int(text)
    if not re.fullmatch(r"-?\d+(\.\d+)?([eE][+-]?\d+)?", text) or not math.isfinite(float(text)):
        raise ValueError
    return float(text)


def check_csv(path, rows, rep):
    try:
        table = list(csv.reader(io.StringIO(path.read_bytes().decode("utf-8"), newline=""), strict=True))
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        rep.error(f"cannot read benchmarks.csv: {type(exc).__name__}: {exc}")
        return
    if not table or table[0] != COLUMNS:
        rep.error("benchmarks.csv header does not match the contract")
        return
    if len(table) - 1 != len(rows):
        rep.error(f"benchmarks.csv has {len(table) - 1} rows, benchmarks.json has {len(rows)}")
        return
    for i, (cells, row) in enumerate(zip(table[1:], rows)):
        if len(cells) != len(COLUMNS):
            rep.error(f"csv row {i} has {len(cells)} cells")
            continue
        if not isinstance(row, dict):
            continue
        for column, text in zip(COLUMNS, cells):
            try:
                value = parse_cell(column, text)
            except (ValueError, KeyError):
                rep.error(f"csv row {i} {column} has an invalid value {text!r}")
                continue
            other = row.get(column)
            if column in NUMBERS and is_number(value) and is_number(other):
                same = abs(value - other) <= allowance(other)
            else:
                same = type(value) is type(other) and value == other
            if not same:
                rep.error(f"csv row {i} {column}={text!r} disagrees with JSON {other!r}")


def check_claims(claims, rows, ratios, rep):
    """Claims are {"index": n, "speedup": x, "baseline_index": m (optional)}."""
    if not isinstance(claims, list):
        rep.error("claims must be a list")
        return
    for n, claim in enumerate(claims):
        where = f"claim {n}"
        if not isinstance(claim, dict) or not is_int(claim.get("index")) or not is_number(claim.get("speedup")):
            rep.error(where + " needs an integer index and a numeric speedup")
            continue
        i = claim["index"]
        if i not in ratios:
            rep.error(f"{where}: row {i} has no valid matching baseline, so no speedup may be claimed")
            continue
        if "baseline_index" in claim:
            b = claim["baseline_index"]
            group = ("run_id", "backend", "device", "op", "shape", "dtype", "scope")
            if not (is_int(b) and 0 <= b < len(rows) and rows[b]["variant"] == baseline_name(rows[i])
                    and all(rows[b][k] == rows[i][k] for k in group)):
                rep.error(f"{where}: row {b} is the wrong baseline for row {i}")
                continue
        if abs(claim["speedup"] - ratios[i]) > 0.005 + 1e-4 * ratios[i]:
            rep.error(f"{where}: speedup {claim['speedup']} but the medians give {ratios[i]:.6g}")


def validate(folder, allow_fixture=None, claims=None):
    """Validate a folder and return a Report. Never raises for bad data."""
    if allow_fixture is None:
        allow_fixture = ALLOW_FIXTURE_DEFAULT
    folder, rep, docs = Path(folder), Report(), {}
    if (folder / PROFILE_MARKER).exists():
        rep.error("this folder was produced under a profiler; its timings are not benchmarks")
    for name in ("hardware.json", "benchmarks.json", "samples.json"):
        try:
            docs[name] = load_json(folder / name)
        except CheckError as exc:
            rep.error(str(exc))
            continue
        if isinstance(docs[name], dict) and docs[name].get("fixture") and not allow_fixture:
            rep.error(name + " is a TEST ONLY fixture and is rejected in real mode")
    hw = check_hardware(docs["hardware.json"], rep) if "hardware.json" in docs else {}
    rep.hardware = hw
    doc = docs.get("benchmarks.json")
    if not isinstance(doc, dict) or not isinstance(doc.get("rows"), list):
        if "benchmarks.json" in docs:
            rep.error("benchmarks.json must be an object with a rows array")
        return rep
    if not is_int(doc.get("schema_version")) or doc["schema_version"] != 1:
        rep.error(f"unsupported schema_version {doc.get('schema_version')!r}")
    run_id = doc.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        rep.error("benchmarks.json run_id must be nonempty text")
    elif hw and hw.get("run_id") != run_id:
        rep.error("run_id differs between hardware.json and benchmarks.json")
    if isinstance(run_id, str) and re.match(r"(?i)^test[-_ ]only(?:[-_ ]|$)", run_id.strip()) and not allow_fixture:
        rep.error("Reserved TEST ONLY run ID cannot be used as a measurement")
    rows = doc["rows"]
    good = {i for i, row in enumerate(rows) if check_row(i, row, rep)}
    seen = {}
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        for key in ("run_id", "backend", "device"):
            want = run_id if key == "run_id" else hw.get(key)
            if hw and row.get(key) != want:
                rep.error(f"row {i} {key}={row.get(key)!r} does not belong to this run ({want!r})")
        key = json.dumps([row.get(k) for k in KEY])
        if key in seen:
            rep.error(f"row {i} duplicates row {seen[key]}")
        seen.setdefault(key, i)
    samples = docs.get("samples.json")
    if samples is not None and not isinstance(samples, dict):
        rep.error("samples.json is not an object")
    samples = {k: v for k, v in samples.items() if k != "fixture"} if isinstance(samples, dict) else {}
    rep.samples = samples
    for key in samples:
        if not re.fullmatch(r"0|[1-9]\d{0,8}", key) or int(key) >= len(rows):
            rep.error(f"samples.json key {key!r} is not a row index")
        elif isinstance(rows[int(key)], dict) and rows[int(key)].get("status") != "ok":
            rep.error(f"row {key} was not measured, yet samples.json holds timings for it")
    for i in sorted(good):
        if rows[i]["status"] == "ok":
            check_statistics(i, rows[i], samples.get(str(i)), rep)
            check_rate(i, rows[i], rep)
    check_csv(folder / "benchmarks.csv", rows, rep)
    rep.rows = rows
    if len(good) != len(rows):
        return rep
    rep.measured = sum(map(usable, rows))
    rep.speedups = speedups(rows)
    rep.slowdowns = [i for i, s in rep.speedups.items() if s < 1]
    embedded = [{"index": i, "speedup": r["speedup"]} for i, r in enumerate(rows) if r.get("speedup") is not None]
    if embedded:
        check_claims(embedded, rows, rep.speedups, rep)
    if claims is not None:
        check_claims(claims, rows, rep.speedups, rep)
    # kf_bench uses one setting per run, so a difference suggests merged or edited rows.
    for i in rep.speedups:
        same = [k for k in KEY if k != "variant"]
        base = next(r for r in rows if usable(r) and r["variant"] == baseline_name(rows[i])
                    and all(r[k] == rows[i][k] for k in same))
        if any(base[c] != rows[i][c] for c in COUNTS):
            rep.warnings.append(f"row {i} {rows[i]['variant']}: its baseline was measured with different iterations or "
                                f"warmup ({base['iterations']}/{base['warmup']} against "
                                f"{rows[i]['iterations']}/{rows[i]['warmup']}), so the speedup is weakly supported")
    short = [i for i in rep.speedups if rows[i]["scope"] == "kernel" and rows[i]["median_ms"] < SHORT_KERNEL_MS]
    if short:
        rep.notes.append(f"kernel medians below {SHORT_KERNEL_MS} ms include launch cost and timer granularity, so do not "
                         f"quote these speedups as kernel gains: rows {', '.join(map(str, short))}")
    for op in sorted({r["op"] for r in rows}):
        absent = [v for v in VARIANTS.get(rows[0]["backend"], {}).get(op, ())
                  if not any(usable(r) and r["op"] == op and r["variant"] == v for r in rows)]
        if absent:
            rep.warnings.append(f"{op}: no measured row for mandatory variant(s) {', '.join(absent)}")
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir")
    ap.add_argument("--fixture-mode", action="store_true",
                    help="TEST ONLY: also accept documents marked fixture=true")
    ap.add_argument("--claims", metavar="FILE", help="JSON list of speedup claims to verify")
    ap.add_argument("--fail-on-slowdown", action="store_true",
                    help="exit 1 when a variant is slower than its matched baseline")
    a = ap.parse_args(argv)
    if not Path(a.dir).is_dir():
        print("ERROR: no such folder: " + a.dir, file=sys.stderr)
        return 2
    try:
        claims = load_json(a.claims) if a.claims else None
    except CheckError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    fixture = a.fixture_mode or ALLOW_FIXTURE_DEFAULT
    if fixture:
        print("*** TEST ONLY: fixture mode. Nothing here is a measurement. ***")
    rep = validate(a.dir, fixture, claims)
    for label, items in (("ERROR", rep.errors), ("WARNING", rep.warnings), ("NOTE", rep.notes)):
        for text in items:
            print(f"{label}: {text}")
    if not rep.errors:
        for i, s in rep.speedups.items():
            r = rep.rows[i]
            print(f"{'SLOWDOWN' if s < 1 else 'SPEEDUP'}: {r['op']} {r['shape']} {r['scope']} "
                  f"{r['variant']} = {s:.4g}x of {baseline_name(r)}")
    states = {s: sum(isinstance(r, dict) and r.get("status") == s for r in rep.rows)
              for s in ("ok", "skipped", "failed")}
    code = rep.exit_code
    if code == 0 and a.fail_on_slowdown and rep.slowdowns:
        code = 1
    print(f"{ {0: 'VALID', 1: 'REJECTED', 3: 'NO MEASUREMENTS'}[code] }: {len(rep.errors)} errors, "
          f"{len(rep.warnings)} warnings; rows ok={states['ok']} skipped={states['skipped']} failed={states['failed']}")
    return code


if __name__ == "__main__":
    sys.exit(main())
