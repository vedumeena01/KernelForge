"""TEST ONLY data. One regression test per defect found by the final audit."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE), str(HERE.parents[1] / "scripts"), str(HERE.parents[1] / "profiling")]
import check  # noqa: E402
import kf_profile  # noqa: E402
import make_report  # noqa: E402
import verify_results as vr  # noqa: E402
from test_verify_results import Folder, measured  # noqa: E402


class Checker(unittest.TestCase):
    def doc(self, variant, output):
        return {"op": "transpose", "shape": "2x3", "variant": variant, "backend": "cuda", "seed": 1,
                "inputs": [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]], "output": output}

    def test_copy_control_is_checked_as_an_identity(self):
        same, swapped = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
        for variant, good, bad in (("copy", same, swapped), ("padded16", swapped, same)):
            check.check_document(self.doc(variant, good), "transpose", variant, "2x3", "cuda", 1)
            with self.assertRaises(check.CheckError):
                check.check_document(self.doc(variant, bad), "transpose", variant, "2x3", "cuda", 1)

    def test_all_variants_match_the_native_program(self):
        native = (HERE.parents[1] / "src/main.cpp").read_text(encoding="utf-8")
        for op in check.OPS:
            names = check.VARIANTS["cuda"][op] + check.EXTRA_VARIANTS["cuda"].get(op, ())
            line = next(x for x in native.splitlines() if x.strip().startswith(f'add("{op}"'))
            listed = set(line.rsplit("{", 1)[1].split("}")[0].replace('"', "").split(","))
            self.assertEqual(set(names), listed)
            self.assertEqual(set(kf_profile.VARIANTS[op] + kf_profile.EXTRAS[op]), listed)

    def test_flag_extends_the_plan(self):
        for flag, count in (([], 188 - 59), (["--all-variants"], 188 - 59 + 12 + 45)):
            planned = []
            with mock.patch.object(check, "run_session", lambda s, plan, neg: planned.extend(plan) or (3, len(plan))), \
                    contextlib.redirect_stdout(io.StringIO()):
                check.main(["--exe", "x", "--backend", "cuda", *flag], _launcher=["x"])
            self.assertEqual(len(planned), count)


class Results(unittest.TestCase):
    def validate(self, folder):
        with tempfile.TemporaryDirectory() as tmp:
            folder.write(tmp)
            return vr.validate(tmp, True)

    def test_unequal_counts_are_flagged(self):
        rep = self.validate(Folder())  # tiled has 3 samples, naive 4
        self.assertEqual(rep.errors, [])
        self.assertRegex("\n".join(rep.warnings), r"different iterations or warmup \(4/5 against 3/5\)")
        f = Folder()
        f.rows[0] = measured("matmul", "31x37x17", "tiled", [2.0, 2.5, 1.5, 2.0])
        f.samples["0"] = [2.0, 2.5, 1.5, 2.0]
        self.assertNotIn("row 0", "\n".join(self.validate(f).warnings))

    def test_launch_dominated_speedups_are_noted(self):
        self.assertEqual(self.validate(Folder()).notes, [])
        f = Folder()
        short = [0.004, 0.005, 0.006]
        f.rows[0], f.samples["0"] = measured("matmul", "31x37x17", "tiled", short), short
        self.assertRegex("\n".join(self.validate(f).notes), "launch cost.*rows 0$")


class Order(unittest.TestCase):
    def report(self, order, tiled):
        f = Folder()
        f.hardware["case_order"] = order
        f.rows[0], f.samples["0"] = measured("matmul", "31x37x17", "tiled", tiled), tiled
        with tempfile.TemporaryDirectory() as tmp:
            f.write(tmp)
            return vr.validate(tmp, True)

    def test_order_sensitive_speedups_are_called_out(self):
        forward = self.report("forward", [2.0, 2.0, 2.0])
        text = "\n".join(make_report.order_section([forward, self.report("reverse", [2.1, 2.1, 2.1])]))
        self.assertEqual((text.count("agrees within"), text.count("ORDER SENSITIVE")), (2, 0))
        text = "\n".join(make_report.order_section([forward, self.report("reverse", [4.0, 4.0, 4.0])]))
        self.assertEqual(text.count("ORDER SENSITIVE"), 1)
        self.assertEqual(make_report.order_section([forward, forward]), [])


class Profiling(unittest.TestCase):
    def test_optional_variants_can_be_profiled(self):
        ops = list(kf_profile.VARIANTS)
        self.assertEqual(len(kf_profile.plan(["ncu"], ops)), 9)
        self.assertEqual(len(kf_profile.plan(["ncu"], ops, extras=True)), 13)


if __name__ == "__main__":
    unittest.main()
