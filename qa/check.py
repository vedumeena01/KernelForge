#!/usr/bin/env python3
"""Independent numerical checker for the kf_bench command line (contract v1).

Runs the real executable in --dump-output mode, reads the inputs it reports in
case.json and recomputes EVERY output element here with plain indexing and
math.fsum. Nothing is imported from native code and no `correct` flag is read.

Exit codes
  0  every planned check passed
  1  at least one numerical or contract failure
  2  bad usage, or the executable is absent
  3  the requested backend is unavailable; nothing was verified
  4  partial coverage: no failure, but some planned checks did not run
Only 0 is a full pass.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

# Unit tests flip this. A real run must never accept a synthetic document.
ALLOW_FIXTURE_DEFAULT = False

U = 2.0 ** -24            # FP32 unit roundoff
FLT_MIN = 2.0 ** -126     # absolute allowance: permits flush-to-zero
FLT_MAX = (2 - 2.0 ** -23) * 2.0 ** 127
PROBABILISTIC = 6.0       # multiplier of sqrt(n) in the statistical bound
DUMP_LIMIT = 65536
OPS = ("matmul", "transpose", "reduce", "vector")
RANK = {"matmul": 3, "transpose": 2, "reduce": 1, "vector": 1}
VARIANTS = {
    "cpu": {op: ("reference",) for op in OPS},
    "cuda": {"matmul": ("naive", "tiled"), "transpose": ("naive", "tiled", "padded"),
             "reduce": ("basic", "warp"), "vector": ("unfused", "fused")},
}
# Documented variants beyond the mandatory ones; `--all-variants` adds them.
EXTRA_VARIANTS = {"cpu": {}, "cuda": {"matmul": ("tiled32",), "transpose": ("tiled16", "padded16", "copy")}}
SHAPES = {
    # M x N x K : A[M,K] * B[K,N]
    "matmul": ("1x1x1", "2x3x4", "7x11x13", "1x37x5", "37x1x5", "31x37x17", "33x17x65",
               "15x16x17", "31x32x33", "32x32x32", "33x31x32", "63x64x65"),
    "transpose": ("1x1", "1x17", "17x1", "7x11", "31x37", "37x31", "15x17", "16x16", "31x32",
                  "32x33", "33x31", "63x65", "64x64", "127x129", "256x256"),
    "reduce": ("1", "2", "3", "7", "31", "32", "33", "63", "64", "65", "255", "256", "257",
               "1003", "1024", "4099", "65536"),
    "vector": ("1", "2", "3", "31", "32", "33", "63", "64", "65", "257", "1003", "4099", "65536"),
}
EXIT_MEANING = {0: "success", 1: "failure", 2: "bad usage",
                3: "backend unavailable or no runnable cases"}


class CheckError(Exception):
    """The program under test broke the contract or produced a wrong number."""


# ---------------------------------------------------------------- strict input
def _no_constant(text):
    raise CheckError("non-standard JSON number " + text)


def _no_duplicates(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise CheckError("duplicate JSON key " + repr(key))
        out[key] = value
    return out


def load_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"),
                          parse_constant=_no_constant, object_pairs_hook=_no_duplicates)
    except (OSError, ValueError, RecursionError) as exc:
        raise CheckError(f"cannot read {Path(path).name}: {exc}") from None


def f32(value):
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:
        raise CheckError(f"{value!r} does not fit FP32") from None


def as_fp32(values, label):
    """Validate a flat list and return the FP32 values it denotes."""
    if not isinstance(values, list):
        raise CheckError(label + " is not a flat array")
    out, rounded, short = [], 0, 0
    for i, v in enumerate(values):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise CheckError(f"{label}[{i}] is not a number: {v!r}")
        try:
            v = float(v)
        except OverflowError:
            raise CheckError(f"{label}[{i}] does not fit FP32") from None
        if not math.isfinite(v):
            raise CheckError(f"{label}[{i}] is not finite")
        r = f32(v)
        if v != r:  # a rounded decimal; count how many digits were kept
            rounded += 1
            digits = repr(v).split("e")[0].replace(".", "").replace("-", "").strip("0")
            short += len(digits) <= 7
        out.append(r)
    # "0.1" is a legitimate shortest round-trip form, so one value proves nothing.
    # About a third of genuine FP32 values fit in 7 digits; in a lossy dump all do.
    if rounded >= 16 and short > 0.7 * rounded:
        raise CheckError(f"{label} lacks FP32 round-trip precision ({short} of {rounded} "
                         "rounded values have at most 7 digits)")
    return out


# ------------------------------------------------------- independent arithmetic
def gamma(n):
    """Relative error bound for n successive roundings.

    The smaller of the rigorous bound n*u/(1-n*u) and the statistical bound
    6*sqrt(n)*u (Higham & Mary, 2019). For n <= 36 the rigorous one applies.
    """
    return 0.0 if n <= 0 else min(n * U / (1 - n * U), PROBABILISTIC * math.sqrt(n) * U)


def expected_lengths(op, dims):
    if op == "matmul":
        m, n, k = dims
        return [m * k, k * n], m * n
    if op == "transpose":
        return [dims[0] * dims[1]], dims[0] * dims[1]
    n = dims[0]
    return ([n], 1) if op == "reduce" else ([n, n], n)


def reference(op, dims, inputs, variant=""):
    """Return (expected, tolerance) lists in FP64, from the definitions."""
    if (op, variant) == ("transpose", "copy"):  # documented identity control, not a transpose
        return list(inputs[0]), [0.0] * len(inputs[0])
    if op == "matmul":
        m, n, k = dims
        a, b = inputs
        want, tol = [], []
        g = gamma(k)  # k products and k-1 additions along any path: at most k roundings
        columns = [[b[p * n + j] for p in range(k)] for j in range(n)]
        for i in range(m):
            row = [a[i * k + p] for p in range(k)]
            for col in columns:
                terms = [x * y for x, y in zip(row, col)]  # exact in FP64
                want.append(math.fsum(terms))
                tol.append(g * math.fsum(map(abs, terms)) + k * FLT_MIN)
        return want, tol
    if op == "transpose":
        m, n = dims
        a = inputs[0]
        return [a[i * n + j] for j in range(n) for i in range(m)], [0.0] * (m * n)
    if op == "reduce":
        x = inputs[0]
        spread = gamma(len(x) - 1) * math.fsum(map(abs, x))
        return [math.fsum(x)], [spread + (FLT_MIN if len(x) > 1 else 0.0)]
    x, y = inputs
    want = [math.fsum((2.0 * p, q)) for p, q in zip(x, y)]
    # 2*x is exact in binary FP, so fused and unfused both round once.
    return want, [U * abs(w) + FLT_MIN for w in want]


def parse_shape(text, op):
    if not isinstance(text, str) or not re.fullmatch(r"[1-9]\d{0,9}(x[1-9]\d{0,9})*", text):
        raise CheckError("bad shape " + repr(text))
    dims = tuple(map(int, text.split("x")))
    if len(dims) != RANK[op]:
        raise CheckError(f"{op} needs {RANK[op]} dimensions, got {text}")
    return dims


def locate(op, dims, index):
    if op == "matmul":
        return f"C[{index // dims[1]},{index % dims[1]}]"
    if op == "transpose":
        return f"T[{index // dims[0]},{index % dims[0]}]"
    return "sum" if op == "reduce" else f"z[{index}]"


def hint(op, dims, inputs, got):
    """Name a recognisable mistake; purely an aid for the reader."""
    if op == "transpose" and got == inputs[0] and min(dims) > 1:
        return "output equals the untransposed input (axes not swapped)"
    if op == "vector":
        if got == inputs[0] or got == inputs[1]:
            return "output is a copy of one input"
        if all(abs(g - (p + q)) <= 2 * U * abs(p + q) + FLT_MIN for g, p, q in zip(got, *inputs)):
            return "looks like x+y, the factor 2 is missing"
    if op == "reduce" and len(inputs[0]) > 1:
        x = inputs[0]
        for name, part in (("last element", x[:-1]), ("first element", x[1:])):
            if abs(got[0] - math.fsum(part)) <= gamma(len(part)) * math.fsum(map(abs, part)):
                return "consistent with omitting the " + name
    if op == "matmul" and dims[0] == dims[1] == dims[2]:
        n = dims[0]
        want, tol = reference(op, dims, inputs)
        if all(abs(got[i * n + j] - want[j * n + i]) <= tol[j * n + i] for i in range(n) for j in range(n)):
            return "output is the transpose of the expected product"
    zeros = sum(1 for g in got if g == 0)
    return f"{zeros} of {len(got)} outputs are exactly zero" if zeros > len(got) // 10 else ""


def check_document(doc, op, variant, shape, backend, seed, allow_fixture=False):
    """Verify one parsed case.json. Raises CheckError, returns statistics."""
    if not isinstance(doc, dict):
        raise CheckError("case.json is not an object")
    if doc.get("fixture") and not allow_fixture:
        raise CheckError("case.json is a TEST ONLY fixture, not output of a real kernel")
    missing = [k for k in ("op", "shape", "variant", "backend", "seed", "inputs", "output") if k not in doc]
    if missing:
        raise CheckError("case.json lacks " + ", ".join(missing))
    for key, want in (("op", op), ("shape", shape), ("variant", variant), ("backend", backend), ("seed", seed)):
        if type(doc[key]) is not type(want) or doc[key] != want:
            raise CheckError(f"case.json {key} is {doc[key]!r}, requested {want!r}")
    dims = parse_shape(shape, op)
    in_len, out_len = expected_lengths(op, dims)
    if not isinstance(doc["inputs"], list) or len(doc["inputs"]) != len(in_len):
        raise CheckError(f"inputs must hold {len(in_len)} array(s)")
    inputs = [as_fp32(v, f"inputs[{i}]") for i, v in enumerate(doc["inputs"])]
    got = as_fp32(doc["output"], "output")
    for i, (v, n) in enumerate(zip(inputs, in_len)):
        if len(v) != n:
            raise CheckError(f"inputs[{i}] has {len(v)} elements, expected {n}")
        if n >= 8 and len(set(v)) < 4:
            raise CheckError(f"inputs[{i}] is almost constant; it could not expose indexing errors")
    if len(got) != out_len:
        raise CheckError(f"output has {len(got)} elements, expected {out_len}")
    want, tol = reference(op, dims, inputs, variant)
    for w in want:
        if abs(w) > FLT_MAX:
            raise CheckError("the exact result overflows FP32; inputs are unsuitable")
    peak = peak_ratio = 0.0
    bad = []
    for i, (g, w, t) in enumerate(zip(got, want, tol)):
        err = abs(g - w)
        peak = max(peak, err)
        if t:
            peak_ratio = max(peak_ratio, err / t)
        if err > t:
            bad.append(i)
    if bad:
        lines = [f"{locate(op, dims, i)} (flat {i}): got {got[i]!r}, expected {want[i]!r}, "
                 f"error {abs(got[i] - want[i]):.3e}, tolerance {tol[i]:.3e}" for i in bad[:3]]
        note = hint(op, dims, inputs, got)
        raise CheckError(f"{len(bad)}/{out_len} wrong elements, peak error {peak:.3e}; "
                         + "; ".join(lines) + (f"; hint: {note}" if note else ""))
    digest = hashlib.sha256()
    for v in inputs:
        digest.update(struct.pack(f"<{len(v)}f", *v))
    return {"elements": out_len, "peak_abs_error": peak, "max_tolerance": max(tol),
            "peak_error_over_tolerance": peak_ratio, "inputs_sha256": digest.hexdigest()}


# ------------------------------------------------------------ process handling
def show(argv):
    return subprocess.list2cmdline(argv) if os.name == "nt" else shlex.join(argv)


def tail(text, limit=300):
    text = " ".join((text or "").split())
    return text if len(text) <= limit else "..." + text[-limit:]


def describe_exit(code):
    if code in EXIT_MEANING:
        return f"exit {code} ({EXIT_MEANING[code]})"
    if code < 0:
        return f"killed by signal {-code}"
    return f"exit {code}" + (f" (0x{code & 0xFFFFFFFF:08X}, crash)" if code > 255 else " (outside the contract)")


def negative_cases(backend):
    """(label, arguments, accepted exit codes). `{out}` marks the output folder."""
    ref = {op: VARIANTS[backend][op][0] for op in OPS}

    def dump(op, shape, variant=None, be=backend):
        return ["--backend", be, "--op", op, "--suite", "smoke", "--out", "{out}",
                "--variant", variant or ref[op], "--shape", shape, "--dump-output"]

    cases = []
    for op, shapes in {
        "matmul": ("0x3x4", "3x0x4", "3x4x0", "-1x3x4", "3x4", "3x4x5x6", "4294967297x1x1",
                   "4294967296x4294967296x1", "2x2x40000", "300x300x1"),
        "transpose": ("0x5", "5x0", "0x0", "3x-4", "3", "3X4", "3xx4", "3x4x", "x3", "3.5x2",
                      "65536x65536", "4294967296x4294967296", "257x256"),
        "reduce": ("0", "-7", "", "abc", "3x4", "1e3", "65537", "4294967297",
                   "18446744073709551617", "99999999999999999999999999"),
        "vector": ("0", "-1", "3x4", "65537", "18446744073709551616"),
    }.items():
        cases += [(f"{op} shape {s!r}", dump(op, s), (2,)) for s in shapes]
    base = ["--suite", "smoke", "--out", "{out}"]
    cases += [
        ("unknown variant", dump("reduce", "8", "no_such_variant"), (2,)),
        ("unknown backend", dump("reduce", "8", be="quantum"), (2,)),
        ("unknown op", ["--backend", backend, "--op", "convolve"] + base, (2,)),
        ("unknown suite", ["--backend", backend, "--op", "reduce", "--suite", "tiny", "--out", "{out}"], (2,)),
        ("unknown flag", ["--backend", backend, "--op", "reduce"] + base + ["--no-such-flag"], (2,)),
        ("missing --out", ["--backend", backend, "--op", "reduce", "--suite", "smoke"], (2,)),
        ("flag without value", ["--backend", backend, "--op", "reduce"] + base + ["--seed"], (2,)),
        ("--shape with op all", ["--backend", backend, "--op", "all"] + base + ["--shape", "8"], (2,)),
        ("--variant with op all", ["--backend", backend, "--op", "all"] + base + ["--variant", ref["reduce"]], (2,)),
        ("--dump-output with op all", ["--backend", backend, "--op", "all"] + base + ["--dump-output"], (2,)),
        ("dump without variant", ["--backend", backend, "--op", "reduce"] + base + ["--shape", "8", "--dump-output"], (2,)),
        ("dump without shape", ["--backend", backend, "--op", "reduce"] + base + ["--variant", ref["reduce"], "--dump-output"], (2,)),
        ("zero iterations", dump("reduce", "8") + ["--iterations", "0"], (2,)),
        ("negative iterations", dump("reduce", "8") + ["--iterations", "-3"], (2,)),
        ("text iterations", dump("reduce", "8") + ["--iterations", "ten"], (2,)),
        ("negative warmup", dump("reduce", "8") + ["--warmup", "-1"], (2,)),
        ("overflowing iterations", dump("reduce", "8") + ["--iterations", "99999999999999999999"], (2,)),
        # "unsupported configuration" and "no runnable cases" both fit here.
        ("variant of the other backend",
         dump("transpose", "3x4", "padded" if backend == "cpu" else "reference"), (2, 3)),
    ]
    return cases


class Session:
    def __init__(self, launcher, backend, *, timeout=120, seed=1234, allow_fixture=False,
                 keep=None, log=print, jobs=1):
        self.launcher = list(launcher)
        self.backend, self.timeout, self.seed = backend, timeout, seed
        self.allow_fixture, self.log = allow_fixture, log
        self.root = Path(keep) if keep else Path(tempfile.mkdtemp(prefix="kf-check-"))
        self.root.mkdir(parents=True, exist_ok=True)
        self.keep = bool(keep)
        self.results, self.count = [], 0
        self.input_hash = {}
        self.jobs, self.lock = jobs, threading.Lock()

    def fresh(self):
        with self.lock:
            self.count += 1
            path = self.root / f"case-{self.count:04d}"
        path.mkdir()
        return path

    def run(self, args, out):
        argv = self.launcher + [str(out) if a == "{out}" else a for a in args]
        try:
            proc = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", timeout=self.timeout, cwd=self.root)
        except subprocess.TimeoutExpired:
            raise CheckError(f"timed out after {self.timeout} s") from None
        except OSError as exc:
            raise CheckError(f"could not start: {exc}") from None
        return proc

    def record(self, kind, name, status, detail="", command=None, **extra):
        text = f"[{status.upper():11}] {kind}: {name}" + (f" | {detail}" if detail else "")
        if status == "failed" and command:
            text += "\n              reproduce: " + command
        with self.lock:
            self.results.append({"kind": kind, "name": name, "status": status, "detail": detail,
                                 "command": command, **extra})
            self.log(text)

    def dump_args(self, op, variant, shape, seed=None, backend=None):
        return ["--backend", backend or self.backend, "--op", op, "--suite", "smoke", "--out", "{out}",
                "--variant", variant, "--shape", shape, "--dump-output", "--iterations", "1",
                "--warmup", "0", "--seed", str(self.seed if seed is None else seed)]

    def repro(self, args):
        return show(self.launcher + ["FRESH_DIR" if a == "{out}" else a for a in args])

    def positive(self, op, variant, shape):
        """Return False when the backend reports itself unavailable."""
        args, name = self.dump_args(op, variant, shape), f"{op}/{variant} {shape}"
        out = self.fresh()
        try:
            proc = self.run(args, out)
            if proc.returncode == 3 and self.backend == "cuda":
                self.record("positive", name, "unavailable", tail(proc.stderr or proc.stdout), self.repro(args))
                return False
            if proc.returncode != 0:
                raise CheckError(f"{describe_exit(proc.returncode)}: {tail(proc.stderr or proc.stdout)}")
            stats = check_document(load_json(out / "case.json"), op, variant, shape,
                                   self.backend, self.seed, self.allow_fixture)
            digest = stats.pop("inputs_sha256")
            with self.lock:
                first = self.input_hash.setdefault((op, shape), digest)
            if first != digest:
                raise CheckError("inputs differ from another variant with the same op, shape and seed")
            self.record("positive", name, "passed",
                        f"n={stats['elements']} peak={stats['peak_abs_error']:.3e} "
                        f"tol<={stats['max_tolerance']:.3e} ratio={stats['peak_error_over_tolerance']:.3f}",
                        self.repro(args), **stats)
        except CheckError as exc:
            self.record("positive", name, "failed", str(exc), self.repro(args))
        finally:
            if not self.keep:
                shutil.rmtree(out, ignore_errors=True)
        return True

    def negative(self, name, args, accepted):
        out = self.fresh()
        try:
            proc = self.run(args, out)
            if proc.returncode not in accepted:
                raise CheckError(f"{describe_exit(proc.returncode)}, expected {' or '.join(map(str, accepted))}")
            if not (proc.stderr + proc.stdout).strip():
                raise CheckError("rejected without any message")
            if any(out.iterdir()):
                raise CheckError("a rejected request still wrote output files")
            self.record("negative", name, "passed", describe_exit(proc.returncode), self.repro(args))
        except CheckError as exc:
            self.record("negative", name, "failed", str(exc), self.repro(args))
        finally:
            if not self.keep:
                shutil.rmtree(out, ignore_errors=True)

    def behaviour(self, name, function, args):
        try:
            self.record("behaviour", name, "passed", function() or "", self.repro(args))
        except CheckError as exc:
            self.record("behaviour", name, "failed", str(exc), self.repro(args))

    def behaviours(self):
        variant = VARIANTS[self.backend]["vector"][0]
        base = self.dump_args("vector", variant, "33")

        def help_text():
            proc = self.run(["--help"], self.root)
            text = proc.stdout + proc.stderr
            missing = [f for f in ("--backend", "--op", "--suite", "--out", "--iterations", "--warmup",
                                   "--seed", "--variant", "--shape", "--dump-output") if f not in text]
            if proc.returncode or missing:
                raise CheckError(f"{describe_exit(proc.returncode)}, undocumented: {missing}")

        def occupied():
            out = self.fresh()
            keep = out / "earlier.txt"
            keep.write_text("precious", encoding="utf-8")
            proc = self.run(base, out)
            # The contract fixes the refusal but not whether it counts as usage.
            if proc.returncode not in (1, 2):
                raise CheckError(f"non-empty output folder: {describe_exit(proc.returncode)}, expected 1 or 2")
            if [p.name for p in out.iterdir()] != ["earlier.txt"] or keep.read_text(encoding="utf-8") != "precious":
                raise CheckError("an earlier run was modified")

        def seeds():
            docs = []
            for seed in (7, 7, 8):
                out = self.fresh()
                proc = self.run(self.dump_args("vector", variant, "33", seed), out)
                if proc.returncode:
                    raise CheckError(describe_exit(proc.returncode))
                doc = load_json(out / "case.json")
                check_document(doc, "vector", variant, "33", self.backend, seed, self.allow_fixture)
                docs.append(doc["inputs"])
            if docs[0] != docs[1]:
                raise CheckError("the same seed produced different inputs")
            if docs[0] == docs[2]:
                raise CheckError("a different seed produced identical inputs")

        def no_fallback():
            out = self.fresh()
            proc = self.run(self.dump_args("reduce", "basic", "33", backend="cuda"), out)
            if proc.returncode == 3:
                if (out / "case.json").exists():
                    raise CheckError("CUDA unavailable, yet a result was written")
                return "CUDA correctly reported unavailable"
            if proc.returncode:
                raise CheckError(f"{describe_exit(proc.returncode)}, expected 3 (or 0 with a GPU)")
            check_document(load_json(out / "case.json"), "reduce", "basic", "33", "cuda", self.seed, self.allow_fixture)
            return "CUDA executed; no CPU fallback seen"

        self.behaviour("--help", help_text, ["--help"])
        self.behaviour("earlier output is preserved", occupied, base)
        self.behaviour("seed controls inputs", seeds, base)
        if self.backend == "cpu":
            self.behaviour("no silent CPU fallback", no_fallback, self.dump_args("reduce", "basic", "33", backend="cuda"))

    def close(self):
        if not self.keep:
            shutil.rmtree(self.root, ignore_errors=True)


def run_session(session, plan, negatives=True):
    """Execute the plan. Returns (exit code, planned but not executed count)."""
    # Dumps test correctness only, so running several at once distorts nothing.
    if not session.positive(*plan[0]):
        session.log("Backend unavailable. This is a skip, not a pass. Nothing was verified.")
        return 3, len(plan)
    with ThreadPoolExecutor(session.jobs) as pool:
        unavailable = list(pool.map(lambda case: session.positive(*case), plan[1:])).count(False)
        if negatives:
            session.behaviours()
            list(pool.map(lambda case: session.negative(*case), negative_cases(session.backend)))
    if any(r["status"] == "failed" for r in session.results):
        return 1, unavailable
    return (4 if unavailable else 0), unavailable


def resolve_exe(text):
    for path in (Path(text), Path(text + ".exe")):
        if path.is_file():
            return path.resolve()
    return None


def main(argv=None, _launcher=None, _allow_fixture=ALLOW_FIXTURE_DEFAULT):
    """`_launcher` exists for unit tests only and has no command-line equivalent."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", required=True, help="path to kf_bench (.exe may be omitted)")
    ap.add_argument("--backend", required=True, choices=("cpu", "cuda"))
    ap.add_argument("--op", choices=OPS, help="limit to one operation (partial coverage, exit 4)")
    ap.add_argument("--extra-variant", action="append", default=[], metavar="OP:NAME",
                    help="also verify a documented optional variant")
    ap.add_argument("--all-variants", action="store_true",
                    help="also verify every documented optional variant of this backend")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--timeout", type=float, default=120, help="seconds per process")
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1),
                    help="concurrent dump processes (default: up to 4); use 1 on a small GPU")
    ap.add_argument("--skip-negative", action="store_true", help="partial coverage, exit 4")
    ap.add_argument("--keep", metavar="DIR", help="keep every dump in this new or empty folder")
    ap.add_argument("--json-report", metavar="FILE")
    a = ap.parse_args(argv)
    if a.timeout <= 0 or not math.isfinite(a.timeout) or a.seed < 0 or not 1 <= a.jobs <= 64:
        ap.error("--timeout must be positive, --seed nonnegative and --jobs between 1 and 64")
    if a.keep and Path(a.keep).exists() and (not Path(a.keep).is_dir() or any(Path(a.keep).iterdir())):
        ap.error("--keep needs a new or empty folder")
    variants = {op: list(v) for op, v in VARIANTS[a.backend].items()}
    documented = [f"{op}:{v}" for op, names in EXTRA_VARIANTS[a.backend].items() for v in names]
    for item in a.extra_variant + (documented if a.all_variants else []):
        op, _, name = item.partition(":")
        if op not in OPS or not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            ap.error("--extra-variant expects OP:NAME")
        if name not in variants[op]:
            variants[op].append(name)
    launcher = _launcher
    if launcher is None:
        exe = resolve_exe(a.exe)
        if exe is None:
            print(f"ERROR: executable not found: {a.exe}. Build it first; nothing was verified.", file=sys.stderr)
            return 2
        launcher = [str(exe)]
    if _allow_fixture:
        print("*** TEST ONLY: fixture mode. This is not evidence about any kernel. ***")
    plan = [(op, v, s) for op in OPS if a.op in (None, op) for v in variants[op] for s in SHAPES[op]]
    session = Session(launcher, a.backend, timeout=a.timeout, seed=a.seed,
                      allow_fixture=_allow_fixture, keep=Path(a.keep).resolve() if a.keep else None, jobs=a.jobs)
    try:
        code, not_run = run_session(session, plan, not a.skip_negative)
    finally:
        session.close()
    if code == 0 and (a.op or a.skip_negative):
        code = 4
    counts = Counter(r["status"] for r in session.results)
    coverage = {f"{op}/{v}": Counter(r["status"] for r in session.results
                                     if r["kind"] == "positive" and r["name"].startswith(f"{op}/{v} "))
                for op in OPS for v in variants[op]}
    print("\nCoverage (positive cases passed / planned)")
    for key, c in coverage.items():
        print(f"  {key:20} {c['passed']:3} / {len(SHAPES[key.split('/')[0]])}")
    verdict = {0: "PASS", 1: "FAIL", 3: "UNAVAILABLE (not a pass)", 4: "PARTIAL (not a full pass)"}[code]
    print(f"\n{verdict}: {counts['passed']} passed, {counts['failed']} failed, "
          f"{not_run} unavailable or not run, backend={a.backend}")
    if a.json_report:
        Path(a.json_report).write_text(json.dumps({
            "fixture": bool(_allow_fixture), "backend": a.backend, "seed": a.seed, "exit_code": code,
            "verdict": verdict, "passed": counts["passed"], "failed": counts["failed"], "not_run": not_run,
            "coverage": {k: dict(v) for k, v in coverage.items()},
            # Reports may be shared, so drop the folder of the executable.
            "results": [{**r, "command": (r["command"] or "").replace(show([launcher[0]]), Path(launcher[0]).name)}
                        for r in session.results],
        }, indent=1, allow_nan=False), encoding="utf-8")
    return code


if __name__ == "__main__":
    sys.exit(main())
