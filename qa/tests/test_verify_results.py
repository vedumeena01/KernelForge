"""TEST ONLY data. Proves that qa/verify_results.py rejects bad result folders."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import verify_results as vr  # noqa: E402

HEAD = {"run_id": "fixture-1", "backend": "cuda", "device": "TEST ONLY device"}


def measured(op, shape, variant, samples, **patch):
    row = {**HEAD, "op": op, "shape": shape, "variant": variant, "dtype": "fp32", "scope": "kernel", "status": "ok",
           "correct": True, "iterations": len(samples), "warmup": 5, **vr.statistics(samples), "gflops": None,
           "gbps": None, "reason": ""}
    size = vr.math.prod(map(int, shape.split("x")))
    if op == "matmul":
        row["gflops"] = 2 * size / (row["median_ms"] * 1e6)
    if op == "transpose":
        row["gbps"] = 8 * size / (row["median_ms"] * 1e6)
    row.update(patch)
    return row


def skipped(**patch):
    row = {**HEAD, "op": "reduce", "shape": "1003", "variant": "warp", "dtype": "fp32", "scope": "kernel",
           "status": "skipped", "correct": False, "iterations": 0, "warmup": 0, "reason": 'needs "more", memory'}
    row.update({c: None for c in vr.NUMBERS})
    row.update(patch)
    return row


class Folder:
    """A consistent synthetic run that a test then damages."""

    def __init__(self):
        a, b, c = [4.0, 5.0, 3.0, 9.0], [2.0, 2.5, 1.5], [8.0, 7.0]
        self.rows = [measured("matmul", "31x37x17", "tiled", b), measured("matmul", "31x37x17", "naive", a),
                     measured("transpose", "31x37", "naive", a), measured("transpose", "31x37", "tiled", c), skipped()]
        self.samples = {"fixture": True, "0": b, "1": a, "2": a, "3": c}
        self.hardware = {"fixture": True, **HEAD, "os": "x", "compiler": "x", "flags": "-O3", "driver": "1",
                         "toolkit": "1", "compute_capability": "8.6", "seed": 1234}
        self.top = {"fixture": True, "schema_version": 1, "run_id": "fixture-1"}
        self.csv_rows = None
        self.csv_header = vr.COLUMNS

    def write(self, path):
        path = Path(path)
        for name, doc in (("hardware", self.hardware), ("samples", self.samples),
                          ("benchmarks", {**self.top, "rows": self.rows})):
            (path / f"{name}.json").write_text(json.dumps(doc), encoding="utf-8")
        with open(path / "benchmarks.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(self.csv_header)
            for r in self.csv_rows or self.rows:
                w.writerow([self.cell(r.get(c)) for c in vr.COLUMNS])

    @staticmethod
    def cell(v):
        return "" if v is None else str(v).lower() if isinstance(v, bool) else v


class Verify(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.f = Folder()

    def check(self, pattern=None, claims=None, fixture=True):
        self.f.write(self.tmp.name)
        rep = vr.validate(self.tmp.name, fixture, claims)
        if pattern is None:
            self.assertEqual(rep.errors, [])
        else:
            self.assertEqual(rep.exit_code, 1)
            self.assertRegex("\n".join(rep.errors), pattern)
        return rep

    def cli(self, *args):
        self.f.write(self.tmp.name)
        proc = subprocess.run([sys.executable, str(HERE.parent / "verify_results.py"), self.tmp.name, *args],
                              capture_output=True, text=True)
        return proc.returncode, proc.stdout + proc.stderr

    def test_valid_folder_and_speedups(self):
        rep = self.check()
        self.assertEqual((rep.exit_code, rep.measured), (0, 4))
        self.assertEqual(rep.speedups, {0: 4.5 / 2.0, 3: 4.5 / 7.5})  # medians by hand
        self.assertEqual(rep.slowdowns, [3])

    def test_statistics_by_hand(self):
        s = vr.statistics([2, 4, 4, 4, 5, 5, 7, 9])
        self.assertEqual((s["median_ms"], s["mean_ms"], s["stddev_ms"], s["p95_ms"]), (4.5, 5, 2, 9))
        self.assertEqual(vr.statistics(range(1, 21))["p95_ms"], 19)
        self.assertEqual(vr.statistics(range(1, 31))["p95_ms"], 29)
        self.assertEqual(vr.statistics(range(1, 101))["p95_ms"], 95)

    def test_exit_statuses(self):
        self.assertEqual(self.cli()[0], 1)  # real mode refuses fixtures
        code, text = self.cli("--fixture-mode")
        self.assertEqual(code, 0, text)
        self.assertIn("TEST ONLY", text)
        self.assertEqual(self.cli("--fixture-mode", "--fail-on-slowdown")[0], 1)
        self.f.rows, self.f.samples = [skipped()], {"fixture": True}
        code, text = self.cli("--fixture-mode")
        self.assertEqual(code, 3)
        self.assertIn("NO MEASUREMENTS", text)
        missing = subprocess.run([sys.executable, str(HERE.parent / "verify_results.py"), "no-such-dir"],
                                 capture_output=True)
        self.assertEqual(missing.returncode, 2)

    def test_real_mode_rejects_fixture_in_any_file(self):
        for keep in ("hardware", "top", "samples"):
            f = self.f = Folder()
            for name in ("hardware", "top", "samples"):
                if name != keep:
                    getattr(f, name).pop("fixture")
            self.check("TEST ONLY", fixture=False)

    def test_bogus_statistics(self):
        for column in vr.TIMES:
            self.f = Folder()
            self.f.rows[1][column] *= 1.01
            self.check(column)

    def test_bogus_rates(self):
        for i, column in ((0, "gflops"), (2, "gbps")):
            self.f = Folder()
            self.f.rows[i][column] *= 1.02
            self.check("gives")
            self.f.rows[i][column] = None
            self.check("lacks " + column)
        self.f = Folder()
        self.f.rows[2]["gflops"] = 5.0
        self.check("without arithmetic")

    def test_vector_reduction_and_transfer_rates(self):
        for op, shape, scope, amount in (
            ("vector", "33", "kernel", 396), ("reduce", "33", "kernel", 136),
            ("vector", "33", "h2d", 264), ("reduce", "33", "d2h", 4),
            ("matmul", "2x3x4", "h2d", 80), ("matmul", "2x3x4", "d2h", 24),
            ("transpose", "3x7", "h2d", 84), ("vector", "33", "end_to_end", 396),
        ):
            with self.subTest(op=op, scope=scope):
                f = self.f = Folder()
                row = measured(op, shape, "extra", [0.5], scope=scope, gflops=None,
                               gbps=amount / 500000)
                f.rows.append(row)
                f.samples["5"] = [0.5]
                self.check()
                row["gbps"] *= 2
                self.check("gives")

    def test_test_only_id_is_reserved(self):
        f = self.f
        for obj in (f.hardware, f.top, f.samples, *f.rows):
            obj.pop("fixture", None)
            if "run_id" in obj:
                obj["run_id"] = "test-only-example"
        self.check("Reserved TEST ONLY", fixture=False)

    def test_rounded_output_is_accepted(self):
        for row in self.f.rows:
            for c in vr.NUMBERS:
                if row[c] is not None:
                    row[c] = float(f"{row[c]:.6g}")
        self.check()

    def test_skipped_row_can_never_be_measured(self):
        self.f.rows[4]["median_ms"] = 1.0
        self.check("skipped but reports median_ms")
        self.f = Folder()
        self.f.samples["4"] = [1.0, 2.0]
        self.check("not measured, yet")
        self.f = Folder()
        self.f.rows[4]["correct"] = True
        self.check("claims correct=true")
        self.f = Folder()
        self.f.rows[4]["reason"] = " "
        self.check("without a reason")
        self.f = Folder()
        self.assertNotIn(4, vr.speedups(self.f.rows))
        self.f.rows[4].update(status="ok", correct=True)
        self.check("must be positive and|zero iterations")

    def test_incorrect_row_cannot_be_ok(self):
        self.f.rows[0]["correct"] = False
        self.check("ok but not correct")
        self.assertEqual(list(vr.speedups(self.f.rows)), [3])

    def test_duplicates_and_run_ids(self):
        self.f.rows.append(dict(self.f.rows[0]))
        self.f.samples["5"] = self.f.samples["0"]
        self.check("duplicates row 0")
        self.f = Folder()
        self.f.rows[0]["run_id"] = "other"
        self.check("does not belong")
        self.f = Folder()
        self.f.hardware["run_id"] = "other"
        self.check("run_id differs")
        self.f = Folder()
        self.f.rows[0]["device"] = "another GPU"
        self.check("does not belong")

    def test_types_and_enums(self):
        for column, value in (("correct", "true"), ("iterations", 3.0), ("iterations", True), ("iterations", 0),
                              ("warmup", -1), ("median_ms", "2"), ("median_ms", 0), ("median_ms", -2), ("p95_ms", None),
                              ("device", ""), ("op", "fft"), ("op", 3), ("backend", "webgpu"), ("scope", "compute"),
                              ("status", "OK"), ("dtype", "fp64"), ("shape", "31x37"), ("shape", "0x1x1"),
                              ("shape", "31X37x17"), ("reason", None), ("median_ms", 10 ** 400)):
            with self.subTest(column=column, value=str(value)[:9]):
                self.f = Folder()
                self.f.rows[0][column] = value
                self.check("row 0")

    def test_missing_column_and_malformed_documents(self):
        del self.f.rows[0]["scope"]
        self.check("lacks scope")
        for rows in (None, {}, [None], [[]]):
            self.f = Folder()
            self.f.rows = rows
            Folder().write(self.tmp.name)
            (Path(self.tmp.name) / "benchmarks.json").write_text(json.dumps({**self.f.top, "rows": rows}))
            self.assertEqual(vr.validate(self.tmp.name, True).exit_code, 1)
        for version in (2, "1", True, None):
            self.f = Folder()
            self.f.top["schema_version"] = version
            self.check("schema_version")

    def test_nan_and_infinity(self):
        self.f.rows[0]["median_ms"] = float("nan")
        self.check("non-standard JSON number NaN")
        self.f = Folder()
        self.f.samples["0"][0] = float("inf")
        self.check("Infinity")

    def test_samples(self):
        del self.f.samples["0"]
        self.check("no raw samples")
        self.f = Folder()
        self.f.samples["0"] = [2.0, 2.0]
        self.check("2 samples but iterations=3")
        self.f = Folder()
        self.f.samples["0"] = [2.0, 0, 1.5]
        self.check("nonpositive")
        for key in ("99", "01", "-1", "x"):
            self.f = Folder()
            self.f.samples[key] = [1.0]
            self.check("not a row index")

    def test_csv(self):
        def damage(**patch):
            self.f = Folder()
            self.f.csv_rows = [dict(r) for r in self.f.rows]
            self.f.csv_rows[0].update(patch)
        for patch, pattern in (({"median_ms": 3.0}, "disagrees"), ({"correct": "True"}, "invalid value"),
                               ({"iterations": "3.0"}, "invalid value"), ({"median_ms": "nan"}, "invalid value"),
                               ({"median_ms": " 2.0"}, "invalid value"), ({"variant": "naive"}, "disagrees"),
                               ({"gbps": 0.0}, "disagrees")):
            with self.subTest(patch):
                damage(**patch)
                self.check(pattern)
        self.f = Folder()
        self.f.csv_header = vr.COLUMNS[::-1]
        self.check("header")
        self.f = Folder()
        self.f.csv_rows = self.f.rows[:-1]
        self.check("4 rows")
        Folder().write(self.tmp.name)
        (Path(self.tmp.name) / "benchmarks.csv").unlink()
        self.assertEqual(vr.validate(self.tmp.name, True).exit_code, 1)

    def test_wrong_baselines(self):
        self.check(claims=[{"index": 0, "speedup": 2.25, "baseline_index": 1}])
        for claim, pattern in (({"index": 0, "speedup": 3.0}, "medians give"),
                               ({"index": 0, "speedup": 2.25, "baseline_index": 2}, "wrong baseline"),
                               ({"index": 0, "speedup": 2.25, "baseline_index": 0}, "wrong baseline"),
                               ({"index": 1, "speedup": 1.0}, "no valid matching"),
                               ({"index": 4, "speedup": 2.0}, "no valid matching"),
                               ({"index": 9, "speedup": 2.0}, "no valid matching"),
                               ({"speedup": 2.0}, "needs")):
            with self.subTest(claim):
                self.check(pattern, claims=[claim])
        self.f.rows[0]["speedup"] = 9.0
        self.check("medians give")

    def test_unmatched_groups_have_no_speedup(self):
        base = measured("matmul", "31x37x17", "naive", [4.0])
        for patch in ({"scope": "end_to_end"}, {"shape": "1x1x1"}, {"device": "z"}, {"backend": "cpu"},
                      {"run_id": "z"}, {"op": "transpose"}):
            self.assertEqual(vr.speedups([base, {**measured("matmul", "31x37x17", "tiled", [2.0]), **patch}]), {})
        copy = measured("transpose", "31x37", "device_copy", [1.0])
        self.assertEqual(vr.speedups([measured("transpose", "31x37", "naive", [2.0]), copy]), {})
        for scope in ("h2d", "d2h"):
            self.assertEqual(vr.speedups([{**base, "scope": scope}, {**base, "scope": scope, "variant": "tiled"}]), {})

    def test_metadata(self):
        for patch, pattern in (({"device": None}, "must be known"), ({"seed": "1234"}, "seed"),
                               ({"flags": r"-IC:\Users\someone\cuda"}, "personal path"),
                               ({"compiler": "/home/someone/bin/nvcc"}, "personal path")):
            self.f = Folder()
            self.f.hardware.update(patch)
            self.check(pattern)
        self.f = Folder()
        del self.f.hardware["driver"]
        self.check("lacks driver")
        self.f = Folder()
        self.f.hardware["driver"] = None
        self.assertIn("driver is null", "\n".join(self.check().warnings))

    def test_profiled_run_is_rejected(self):
        self.f.write(self.tmp.name)
        (Path(self.tmp.name) / vr.PROFILE_MARKER).write_text("{}")
        self.assertRegex("\n".join(vr.validate(self.tmp.name, True).errors), "under a profiler")

    def test_missing_mandatory_variant_is_reported(self):
        self.assertIn("reduce: no measured row for mandatory variant(s) basic, warp", self.check().warnings)


if __name__ == "__main__":
    unittest.main()
