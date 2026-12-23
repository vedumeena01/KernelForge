"""TEST ONLY data. Proves that qa/check.py detects wrong results."""
import copy
import math
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import check  # noqa: E402

# Worked out by hand, not by any program.
HAND = {
    # [[1,2,3],[4,5,6]] * [[7,8],[9,10],[11,12]] ; M=2 N=2 K=3
    "matmul": ("2x2x3", [[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]], [58, 64, 139, 154]),
    "transpose": ("2x3", [[1, 2, 3, 4, 5, 6]], [1, 4, 2, 5, 3, 6]),
    "reduce": ("5", [[1.5, -2, 4, 0.25, -0.75]], [3.0]),
    "vector": ("4", [[1, -2, 0, 0.5], [10, 20, -30, 0.25]], [12, 16, -30, 1.25]),
}


def document(op, shape=None, inputs=None, output=None, **extra):
    s, i, o = HAND[op]
    return {"fixture": True, "op": op, "shape": shape or s, "variant": "v", "backend": "cuda", "seed": 1,
            "inputs": copy.deepcopy(inputs or i), "output": list(o if output is None else output), **extra}


def verify(doc, allow=True):
    return check.check_document(doc, doc["op"], "v", doc["shape"], "cuda", 1, allow)


def ramp(n, step=0.37):
    return [check.f32(math.sin(1 + i * step)) for i in range(n)]


class Documents(unittest.TestCase):
    def rejected(self, doc, pattern, allow=True):
        with self.assertRaisesRegex(check.CheckError, pattern):
            verify(doc, allow)

    def test_hand_computed_vectors_pass(self):
        for op in HAND:
            with self.subTest(op):
                self.assertEqual(verify(document(op))["peak_abs_error"], 0)

    def test_each_single_corruption_is_found(self):
        for op, (_, _, output) in HAND.items():
            for i in range(len(output)):
                with self.subTest(op=op, i=i):
                    bad = list(output)
                    bad[i] += 0.001 if op != "transpose" else check.f32(1e-6)
                    bad[i] = check.f32(bad[i])
                    self.rejected(document(op, output=bad), "wrong elements")

    def test_swapped_axes(self):
        self.rejected(document("transpose", output=HAND["transpose"][1][0]), "axes not swapped")

    def test_wrong_strides_in_rectangular_products(self):
        m, n, k = 31, 37, 17
        a, b = ramp(m * k), ramp(k * n, 0.61)
        good, _ = check.reference("matmul", (m, n, k), [a, b])
        good = [check.f32(v) for v in good]
        verify(document("matmul", "31x37x17", [a, b], good))
        wrong_a = [check.f32(sum(a[(i * m + p) % len(a)] * b[p * n + j] for p in range(k)))
                   for i in range(m) for j in range(n)]
        wrong_b = [check.f32(sum(a[i * k + p] * b[(p * k + j) % len(b)] for p in range(k)))
                   for i in range(m) for j in range(n)]
        for bad in (wrong_a, wrong_b):
            self.rejected(document("matmul", "31x37x17", [a, b], bad), "wrong elements")

    def test_missing_tail_tile_and_missing_last_product(self):
        m, n = 33, 65
        a = ramp(m * n)
        out = [a[i * n + j] if i < 32 and j < 64 else 0.0 for j in range(n) for i in range(m)]
        self.rejected(document("transpose", "33x65", [a], out), "wrong elements")
        a, b = ramp(33 * 65), ramp(65 * 17, 0.7)
        out = [check.f32(sum(a[i * 65 + p] * b[p * 17 + j] for p in range(64))) for i in range(33) for j in range(17)]
        self.rejected(document("matmul", "33x17x65", [a, b], out), "wrong elements")

    def test_reduction_omissions_and_double_count(self):
        for n in (31, 32, 33, 1003):
            x = [abs(v) + 0.1 for v in ramp(n)]
            x = [check.f32(v) for v in x]
            verify(document("reduce", str(n), [x], [check.f32(math.fsum(x))]))
            for bad in (x[:-1], x[1:], x + x[-1:], x[: n // 32 * 32 - 1]):
                with self.subTest(n=n, size=len(bad)):
                    self.rejected(document("reduce", str(n), [x], [check.f32(math.fsum(bad))]), "wrong elements")

    def test_vector_missing_factor(self):
        x, y = HAND["vector"][1]
        self.rejected(document("vector", output=[p + q for p, q in zip(x, y)]), "factor 2")

    def test_sequential_fp32_accumulation_is_allowed(self):
        x = [check.f32(abs(v)) for v in ramp(4099)]
        s = 0.0
        for v in x:
            s = check.f32(s + v)
        self.assertNotEqual(s, math.fsum(x))
        verify(document("reduce", "4099", [x], [s]))

    def test_fused_and_unfused_rounding_allowed_but_two_ulp_is_not(self):
        x, y = ramp(64), ramp(64, 1.1)
        z = [check.f32(2 * p + q) for p, q in zip(x, y)]
        verify(document("vector", "64", [x, y], z))
        z[40] = check.f32(z[40] * (1 + 2 ** -22))
        self.rejected(document("vector", "64", [x, y], z), r"z\[40\]")

    def test_element_counts(self):
        self.rejected(document("matmul", output=[58, 64, 139]), "3 elements, expected 4")
        self.rejected(document("reduce", output=[3, 0]), "expected 1")
        self.rejected(document("vector", inputs=[[1, 2, 3], [1, 2, 3, 4]]), "expected 4")
        self.rejected(document("matmul", inputs=[[1, 2]]), "2 array")

    def test_nonfinite_types_and_precision(self):
        for value, pattern in ((float("nan"), "not finite"), (float("inf"), "not finite"), (True, "not a number"),
                               ("3", "not a number"), (None, "not a number"), (1e39, "does not fit"),
                               (10 ** 400, "does not fit")):
            with self.subTest(value=str(value)[:9]):
                self.rejected(document("reduce", output=[value]), pattern)
        verify(document("reduce", "1", [[0.1]], [0.100000001]))  # shortest and nine-digit forms

    def test_print_precision(self):
        def nine(v):
            return float(f"{v:.9g}")

        def shortest(v):
            return next(float(f"{v:.{p}g}") for p in range(1, 10) if check.f32(float(f"{v:.{p}g}")) == v)
        x = ramp(1003)
        for form in (float, nine, shortest):
            verify(document("transpose", "1x1003", [list(map(form, x))], list(map(form, x))))
        for digits in (5, 6, 7):
            lossy = [float(f"{v:.{digits}g}") for v in x]
            self.rejected(document("transpose", "1x1003", [lossy], lossy), "round-trip")

    def test_metadata_must_match_the_request(self):
        for key, value in (("op", "vector"), ("shape", "3x2"), ("variant", "w"), ("backend", "cpu"),
                           ("seed", 2), ("seed", 1.0)):
            doc = document("transpose")
            doc[key] = value
            with self.assertRaisesRegex(check.CheckError, key):
                check.check_document(doc, "transpose", "v", "2x3", "cuda", 1, True)
        doc = document("reduce")
        del doc["inputs"]
        self.rejected(doc, "lacks inputs")

    def test_uninformative_inputs_rejected(self):
        self.rejected(document("transpose", "4x5", [[1.0] * 20], [1.0] * 20), "almost constant")

    def test_real_mode_rejects_fixture(self):
        self.rejected(document("reduce"), "TEST ONLY", allow=False)

    def test_strict_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "case.json"
            for text in ('{"a": NaN}', '{"a": Infinity}', '{"a": 1, "a": 2}', "{", "\xff"):
                path.write_bytes(text.encode("latin-1"))
                with self.assertRaises(check.CheckError):
                    check.load_json(path)

    def test_plan_covers_the_assignment(self):
        self.assertTrue({"1x1x1", "31x37x17", "33x17x65"} <= set(check.SHAPES["matmul"]))
        self.assertTrue({"1x1", "31x37", "33x31"} <= set(check.SHAPES["transpose"]))
        self.assertTrue({"1", "31", "32", "33", "1003"} <= set(check.SHAPES["reduce"]))
        for op, shapes in check.SHAPES.items():
            for s in shapes:
                ins, out = check.expected_lengths(op, check.parse_shape(s, op))
                self.assertLessEqual(max(ins + [out]), check.DUMP_LIMIT)

    def test_exit_code_wording(self):
        self.assertIn("bad usage", check.describe_exit(2))
        self.assertIn("signal 11", check.describe_exit(-11))
        self.assertIn("0xC0000005", check.describe_exit(0xC0000005))


if __name__ == "__main__":
    unittest.main()
